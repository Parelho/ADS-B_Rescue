#include <iostream>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <chrono>
#include <thread>
#include <wiringPi.h>
#include <pigpio.h>
#include <wiringSerial.h>
#include "../include/shared_data.h"
#include "../include/wan_keys.h"
//#include <json/json.h>
// #include <opencv2/opencv.hpp>
#include "../include/PiHal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <linux/if.h>
#include <cstdint>
#include "shared_data.h"
#include <cstdio>
#include <cstdint>
#include <mutex>
#include <sstream>
#include <unordered_set>

// util pinagem cm3   https://elinux.org/RPi_BCM2835_GPIOs

typedef struct 
{
  long can_id;
  char data[8];
}Can_frame_mauasat ;
Can_frame_mauasat can_frame_mauasat;
Can_frame_mauasat new_frame;
Can_frame_mauasat frames[40];
Can_frame_mauasat frame_ADSB;

struct CANMessage
{
    std::string type;
    std::string data;
    int64_t timestamp;
};
std::vector<CANMessage> can_messages;
std::mutex can_messages_mutex;

struct ADSBMessage
{
    std::string message;
    int64_t timestamp;
};
std::vector<ADSBMessage> adsb_messages;
std::mutex ADSB_messages_mutex;
std::vector<std::string> adsb_lora_messages;

//==========================================================================================
// FUNCOES
//==========================================================================================
#pragma region FUNCOES

int main();
int initializeTimer();
void sendATCommand(const char *cmd, int serial_port);
void processCommand(const std::string &command, int serial_port);
void initializeLoRa(int serial_port);
void initializeSystem(int serial_port);
char send_can(long can_id, char *data);
char recieve_can(long *can_id, char *data);
void can_thread(int id);
void lora_thread(int id);
void ADSB_thread(int id);
void backup_thread(int id);

char LED_STATUS_PIN = 32;

std::string deveui_var = "00:00:00:00:00:00:00:00";
std::string devadd_var = "00:00:00:00";

// Não descomentar, fica travando o rasp
// std::string command_photo = "sudo raspistill -cs 0 -o /home/pi/cubesat/image.jpg -h 1080 -w 1920 --colfx 128:128 -ex backlight -t 1";

long can_id_tx = 0;
char data_tx[8];

long can_id = 0;
char data[8];
char result;

int serial_port; // indicador de qual serial
int serial_port_ADSB; // indicador de qual serial
int contador = 0;
int ciclos = 0;
time_t time_last, time_now;
int frames_pos = 0;
bool status = 0;
char command_at[250];
char command_at_ADSB[250];

std::string response_ADSB = "000000000000000000000000";
std::string response_ADSB_high = "000000000000000000000000";
std::string response_ADSB_low = "000000000000000000000000";

char send_can(long can_id, char *data) 
{
    int s; 
    unsigned long aux_l;
	struct sockaddr_can addr;
	struct ifreq ifr;
	struct can_frame frame;

	if ((s = socket(PF_CAN, SOCK_RAW, CAN_RAW)) < 0)
    {
		perror("Socket");
		return 1;
	}

	strcpy(ifr.ifr_name, "can0");
	ioctl(s, SIOCGIFINDEX, &ifr);

	memset(&addr, 0, sizeof(addr));
	addr.can_family = AF_CAN;
	addr.can_ifindex = ifr.ifr_ifindex;

	if (bind(s, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
		perror("Bind");
		return 1;
	}

	frame.can_dlc = 8; // can payload size in bytes

	//aux_l = (frame.can_id & CAN_EFF_MASK) >> 18;
	//aux_l += ((frame.can_id & CAN_EFF_MASK) & 0x0003FFFF ) <<11;
	
    aux_l = ( can_id & 0x1FFFFFFF) >> 11;
    aux_l +=( can_id & 0x00000FFF) << 18; 
	frame.can_id = CAN_EFF_FLAG | aux_l;   /// DEFINE EXTENDED
	for (int i = 0; i < 8; i++) 
    {
		frame.data[i] = data[i];
	}

	if ( write(s, &frame, sizeof(frame)) != sizeof(frame) ) 
    {
		perror("Write");
		return 1;
	}

	if (close(s) < 0) 
    {
		perror("Close");
		return 1;
	}
	return 0;
}

char recieve_can(long *can_id, char *data) 
{
	int s; 
	int nbytes;
    unsigned long aux_l;
	struct sockaddr_can addr;
	struct ifreq ifr;
	struct can_frame frame;

	if ((s = socket(PF_CAN, SOCK_RAW, CAN_RAW)) < 0) 
    {
		perror("Socket");
		return 1;
	}

	strcpy(ifr.ifr_name, "can0");
	ioctl(s, SIOCGIFINDEX, &ifr);

	memset(&addr, 0, sizeof(addr));
	addr.can_family = AF_CAN;
	addr.can_ifindex = ifr.ifr_ifindex;

	if (bind(s, (struct sockaddr *)&addr, sizeof(addr)) < 0) 
    {
		perror("Bind");
		return 1;
	}

	nbytes = read(s, &frame, sizeof(frame));

	if (nbytes < 0) 
    {
		perror("Read");
		return 1;
	}

	aux_l = (frame.can_id & CAN_EFF_MASK) >> 18;
	aux_l += ((frame.can_id & CAN_EFF_MASK) & 0x0003FFFF ) <<11;
	*can_id = aux_l;

	for (int i = 0; i < 8; i++) 
    {
		data[i] = frame.data[i];
	}
           
    close(s);
	return 0;
}



int initializeTimer(void)
{
  return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}



/* Function: Send a AT Command to Lora Module
 * Parameters: Pointer to a char vector
 * Return: None
*/
void sendATCommand(const char *cmd, int serial_port){
    serialFlush(serial_port);
    int timerSend = millis();
    std::cout << "TX Lora>> " << cmd << std::endl;
    serialPuts(serial_port, cmd);
    serialPuts(serial_port, "\n");
    std::string response;
    
    bool responseReceived = false;

    while ((timerSend + 1000) > millis()) 
    {
        while (serialDataAvail(serial_port)) 
        {
            char c = serialGetchar(serial_port);
            if (c == '\r' || c == '\n') 
            {
                if (!response.empty()) { // Se já capturou alguma coisa, encerra a leitura
                    responseReceived = true;
                    break;
                }
            } 
            else 
            {
                response += c;
            }
        }
        if (responseReceived) 
        {
            break;
        }
    }

    if (!response.empty()) 
    {
        std::cout << "Response: " << response << std::endl;
    } 
    else 
    {
        std::cout << "No response received within the timeout period." << std::endl;
    }

    if (cmd == "AT+RECVB=?") 
    {
        processCommand(response,serial_port);
    }
    if (cmd == "AT+DEUI=?") 
    {
        devadd_var = response.substr(12,11);
        std::cout << "\nResponse: " << devadd_var << std::endl;
    }
    
}

void processCommand(const std::string &command, int serial_port) {
    char buffer[200];
    char bufferPayload[200];
    size_t offset = 0;
    signed int aux_int = 0;

    if (command.size() > 2) 
    {
        std::string substring = command.substr(2,4);
        std::cout << substring;
        if (substring == "0001") 
        {
            std::cout << "RX_lora>>>>>>> aciona deplyer" << std::endl;
            can_id = 0x00003006; //
            data[0] = 0x80; // l
            data[1] = 0x00; // 
            data[2] = 0x00; //
            data[3] = 0x00; //
            data[4] = 0x00; // 
            data[5] = 0x00; // 
            data[6] = 0x00; // 
            data[7] = 0x00; //         
            send_can(can_id, data);
        }
        else if (substring == "0002") 
        {
            std::cout << "RX_lora>>>>>>> desliga deplyer" << std::endl;
            can_id = 0x00003006; //
            data[0] = 0x00; // l
            data[1] = 0x00; // 
            data[2] = 0x00; //
            data[3] = 0x00; //
            data[4] = 0x00; // 
            data[5] = 0x00; // 
            data[6] = 0x00; // 
            data[7] = 0x00; //         
            send_can(can_id, data);
        }
        else if (substring == "0003") 
        {
            std::cout << "RX_lora>>>>>>> msg3" << std::endl;
        }
        else if (substring == "0004") 
        {
            std::cout << "RX_lora>>>>>>> desliga atitude" << std::endl;
            can_id = 0x00002004; //
            data[0] = 0x00; // 0
            data[1] = 0x00; // 
            data[2] = 0x00; //
            data[3] = 0x00; //
            data[4] = 0x00; // 
            data[5] = 0x00; // 
            data[6] = 0x00; // 
            data[7] = 0x00; //         
            send_can(can_id, data);
        }
        else if (substring == "0005") 
        {
            std::cout << "RX_lora>>>>>>> aciona atitude" << std::endl;
            can_id = 0x00002004; //
            data[0] = 0x80; // l
            substring = command.substr(6,4);
            strncpy(buffer, substring.c_str(), 4);
            sscanf(buffer, "%04X", &aux_int);
            buffer[4] = '\0';
            std::cout << "azimute:" << aux_int << std::endl;
            data[1] = (char)(aux_int>>8); // 
            data[2] = (char)aux_int; //
            data[3] = 0x00; //
            data[4] = 0x00; // 
            data[5] = 0x00; // 
            data[6] = 0x00; // 
            data[7] = 0x00; //         
            send_can(can_id, data);
        }
    }
}

void initializeLoRa(int serial_port) 
{
    std::this_thread::sleep_for(std::chrono::milliseconds(2000));
    char command_at[200];

    std::cout << "Initializing LoRa: " << std::endl;
    sendATCommand("ATZ", serial_port); // Resetando o módulo
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    sendATCommand("AT", serial_port); // Resetando o módulo
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    sendATCommand("AT", serial_port); // Resetando o módulo
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    sendATCommand("AT", serial_port); // Resetando o módulo
    std::this_thread::sleep_for(std::chrono::milliseconds(300));

    sendATCommand("AT+NJM=0", serial_port); // Modo de Join ABP
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    sendATCommand("AT+CLASS=A", serial_port); // Classe A
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    sendATCommand("AT+DR=3", serial_port);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));    
    sendATCommand("AT+DEUI=?", serial_port);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    sprintf(command_at, "AT+APPSKEY=%s", APPSKEY);
    sendATCommand(command_at, serial_port);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    sprintf(command_at, "AT+NWKSKEY=%s", NWKSKEY);
    sendATCommand(command_at, serial_port);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    sprintf(command_at, "AT+DADDR=%s", devadd_var);
    sendATCommand(command_at, serial_port);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    sendATCommand("AT+RX1DL=1000", serial_port);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    sendATCommand("AT+RX2DL=2000", serial_port);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    sendATCommand("AT+RX2FQ=923300000", serial_port);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    sendATCommand("AT+TXP=10", serial_port);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    sprintf(command_at, "AT+SAVE");
    sendATCommand(command_at, serial_port);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    std::cout << "LoRa module configured and ready." << std::endl;
}

void initializeSystem(int serial_port)
{
   initializeLoRa(serial_port);
}

void handle_sigint(int signal ) 
{
    std::cout << "\nCaught Ctrl+C (signal " << signal << "). Cleaning up..." << std::endl;
    serialClose(serial_port);
    std::exit(0); // Exit gracefully
}

std::string to_hex(long value)
{
    std::stringstream ss;
    ss << std::hex << std::uppercase << value;
    
    return ss.str();
}

//==========================================================================================
// MAIN
//==========================================================================================
#pragma region MAIN
int main()
{
    gpioInitialise();
    wiringPiSetupGpio();
    pinMode(LED_STATUS_PIN, OUTPUT);
    digitalWrite(LED_STATUS_PIN,status);

    system("sudo rm -rf /tmp/*");
    
    const char compilation_date[] = "Compiled on " __DATE__ " at " __TIME__ "";
    std::cout << "Cubesat sw 0.0.001 " << compilation_date << std::endl;

    std::string command_1 = "sudo systemctl stop serial-getty@ttyAMA0";
    system(command_1.c_str()); 
    int baudRate = 9600; // Defina a taxa de transmissão desejada
    std::string device = "/dev/ttyAMA0"; // Verifique a porta correta
    std::string command = "sudo stty -F " + device + " " + std::to_string(baudRate);
    system(command.c_str());
    serial_port = serialOpen(device.c_str(), baudRate); 
    serialFlush(serial_port);

    command_1 = "sudo systemctl stop serial-getty@ttyS0";
    system(command_1.c_str()); 
    int baudRate_ADSB = 115200;
    serial_port_ADSB = serialOpen("/dev/serial1", baudRate_ADSB);
    if (serial_port_ADSB < 0)
    {
        std::cerr << "Failed to open /dev/serial1" << std::endl;
        return 1;
    }
    std::cout << "Opened ADS-B serial port successfully."
            << std::endl;
    serialFlush(serial_port_ADSB);       

    std::signal(SIGINT, handle_sigint); 
    std::cout << "Running... Press Ctrl+C to interrupt.\n";
    std::this_thread::sleep_for(std::chrono::milliseconds(1000));

    if (serial_port < 0) 
    {
        std::cerr << "Error opening serial port" << std::endl;
        return 1;
    }
    else
    {
      std::cerr << "Sucess opening serial port!" << std::endl;
    }

    initializeSystem(serial_port);
    
    std::this_thread::sleep_for(std::chrono::milliseconds(1000));
    sprintf(command_at, "AT+SEND=251:Mauasat online %s", compilation_date);
    sendATCommand(command_at , serial_port);
    std::this_thread::sleep_for(std::chrono::milliseconds(1000));

    system("sudo ip link set can0 down"); 
    system("sudo ip link set can0 up type can bitrate 250000"); 

    time(&time_last);

    // Criar threads
    std::thread t1(can_thread,  1);
    std::thread t2(lora_thread, 2);
    std::thread t3(backup_thread, 3);
    std::thread t4(ADSB_thread, 4);


    std::cout << "Threads criadas, aguardando finalizacao." << std::endl;

    // Esperar as threads completarem
    t1.join();
    t2.join();
    t4.join();

    std::cout << "Todas as threads finalizaram. Programa principal encerrado." << std::endl;

    return 0;
}

void envia_payload_ads_b( void ) // essa rotina é chamada a varias vezes dentro da thread_lora
{
    #define QTD_N_MSG_ADSB 5 

    sprintf(command_at,"AT+SEND=250:[");
    static unsigned int contador_adsb_lora = 0;
    if (!adsb_lora_messages.empty())
    {
        // Remove duplicates from adsb_lora_messages, keeping the first occurrence of each message and preserving the original order.
        std::lock_guard<std::mutex> lock(ADSB_messages_mutex);

        std::unordered_set<std::string> seen;
        std::vector<std::string> unique_messages;
        unique_messages.reserve(adsb_lora_messages.size());

        for (const std::string &msg : adsb_lora_messages)
        {
            if (seen.insert(msg).second) // true only the first time msg is seen
            {
                unique_messages.push_back(msg);
            }
            else
            {
                std::cout << "Deleted duplicate ADS-B: " << msg << std::endl;
            }
        }
        adsb_lora_messages = std::move(unique_messages);

        can_id_tx = 0x000600C8; //vai adicionar11
        while (!adsb_lora_messages.empty() && contador_adsb_lora < QTD_N_MSG_ADSB)
        {
            contador_adsb_lora++;    

            // std::cout << "lista adsb: ";
            // for (const std::string message : adsb_lora_messages)
            // {
            //     printf("{%s} ", message.c_str());
            // }
            // std::cout << std::endl;

            can_id_tx++;

            std::string response_ADSB_vector = adsb_lora_messages.front();
            adsb_lora_messages.erase(adsb_lora_messages.begin());
            // Repetir as duas linhas acima para obter o próximo ADS-B da lista
            // envia lora ADSB       

            response_ADSB_high = response_ADSB_vector.substr(0, 14);  // std::cout <<response_ADSB_high << std::endl;
            response_ADSB_low  = response_ADSB_vector.substr(14, 27); // std::cout <<response_ADSB_low << std::endl;
            sprintf(command_at,"%s\"%X:%s\"",command_at, can_id_tx, response_ADSB_high.c_str());

            can_id_tx++; //
            sprintf(command_at,"%s,\"%X:%s\"",command_at, can_id_tx, response_ADSB_low.c_str());


            if (!adsb_lora_messages.empty() && contador_adsb_lora < QTD_N_MSG_ADSB)
            {
                sprintf(command_at,"%s,",command_at); 
            }
            else
            {
                sprintf(command_at,"%s]",command_at);
            }
        }
        sendATCommand(command_at , serial_port);
        std::this_thread::sleep_for(std::chrono::milliseconds(2000));
        sendATCommand("AT+RECVB=?", serial_port);
        std::this_thread::sleep_for(std::chrono::milliseconds(3000));
    }
    contador_adsb_lora = 0; 
}




void can_thread(int id) 
{
    static unsigned char contador_can = 0;
    std::cout << "can_thread " << id << " iniciada." << std::endl;
    while(1)
    {      
        contador_can = 0;

        while(contador_can < 100)
        {
            contador_can++;
            status = !status;
            digitalWrite(LED_STATUS_PIN,status);

            result = recieve_can(&can_id, data);
            if (!result) 
            {
                // Check if a frame for this can_id was already accounted for during the last second
                int frame_exists = 0;
                int pos_to_replace = -1;
                for (int i = 0; i < frames_pos; i++) 
                {
                    if (frames[i].can_id == can_id) 
                    {
                        frame_exists = 1;
                        pos_to_replace = i;
                        // printf("Replacing frame\n");
                    break;
                    }
                }

                new_frame.can_id = can_id;
                //printf(">%X \n",can_id);

                for (int i = 0; i < 8; i++) 
                {
                    new_frame.data[i] = data[i];
                }
                if (frame_exists) 
                {
                    frames[pos_to_replace] = new_frame;
                } 
                else 
                {
                    if (frames_pos < 40)
                    {
                        frames[frames_pos++] = new_frame;
                    }
                }
            }  
        }
        status = 1;
        digitalWrite(LED_STATUS_PIN,status);

        can_id_tx = 0x0000F800; //
        data_tx[0] = 0x00; // l
        data_tx[1] = 0x00; // 
        data_tx[2] = 0x00; //
        data_tx[3] = 0x00; //
        data_tx[4] = 0x00; // 
        data_tx[5] = 0x00; // 
        data_tx[6] = 0x00; // 
        data_tx[7] = ciclos; //         
        result = send_can(can_id_tx, data_tx);    

    }
    std::cout << "can_thread " << id << " finalizada." << std::endl;
}
void lora_thread(int id) 
{
    std::uint16_t area_spill = 0;
    std::uint16_t area_spill_pct = 0;
    std::uint32_t mmsi_ADSB = 0;
    int i = 0;

    size_t first_comma_pos = 0;
    size_t start_pos = 0;
    size_t end_pos = 0;
    std::string delimiter = ",";
    std::string partial_line_ADSB = "00000000000000000000000000";

    std::cout << "lora_thread " << id << " iniciada." << std::endl;
    std::this_thread::sleep_for(std::chrono::milliseconds(5000));

    while(1)
    {
        int64_t timestamp_can = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()
        ).count();

        sprintf(command_at,"AT+SEND=250:[");
        for (i = 0; i < frames_pos; i++) 
        {
            char buffer_can[3];
            std::string data_can = "";

            for (int j = 0; j < 8; j++) 
            {
                snprintf(buffer_can, sizeof(buffer_can), "%02X", frames[i].data[j]);
                data_can += buffer_can;
            }
            // std::cout << "CAN TM: " << data_can << std::endl;
            
            std::lock_guard<std::mutex> lock(can_messages_mutex);
            can_messages.push_back({to_hex(frames[i].can_id), data_can, timestamp_can});

            sprintf(command_at,"%s\"%X:%02X%02X%02X%02X%02X%02X%02X%02X\"",command_at, frames[i].can_id, frames[i].data[0], frames[i].data[1], frames[i].data[2], frames[i].data[3], frames[i].data[4], frames[i].data[5], frames[i].data[6], frames[i].data[7]);
            if ((i == 4) || (i == 9) || (i == 14)|| (i == 19) || (i == 24)|| (i == 29))
            {
                sprintf(command_at,"%s]",command_at);
                sendATCommand(command_at , serial_port);
                std::this_thread::sleep_for(std::chrono::milliseconds(2000));
                sprintf(command_at,"AT+SEND=250:[");
                sendATCommand("AT+RECVB=?", serial_port);
                std::this_thread::sleep_for(std::chrono::milliseconds(3000));
            }
            else
            {
                if (i+1 < frames_pos)
                {
                    sprintf(command_at,"%s,",command_at); 
                }
                else
                {
                    sprintf(command_at,"%s]",command_at);
                    sendATCommand(command_at , serial_port);
                    std::this_thread::sleep_for(std::chrono::milliseconds(2000));
                    sendATCommand("AT+RECVB=?", serial_port);
                    std::this_thread::sleep_for(std::chrono::milliseconds(3000));
                }
            }
        }

        {           
            // mutex
            char buffer_can[3];
            std::string data_can = "";
            for (int i = 0; i < 8; i++) 
            {
                snprintf(buffer_can, sizeof(buffer_can), "%02X", data_tx[i]);
                data_can += buffer_can;
            }
            // std::cout << "TC CAN: " << data_can << std::endl;
            std::lock_guard<std::mutex> lock(can_messages_mutex);
            can_messages.push_back({to_hex(frames[i].can_id), data_can, timestamp_can});
        }   

        // function envia payload ADS-B
        envia_payload_ads_b();

        // tc can 0xf800
        sprintf(command_at,"AT+SEND=250:[\"%X:%02X%02X%02X%02X%02X%02X%02X%02X\"", can_id_tx, data_tx[0], data_tx[1], data_tx[2], data_tx[3], data_tx[4], data_tx[5], data_tx[6], data_tx[7]);

        sprintf(command_at,"%s]",command_at);
        sendATCommand(command_at , serial_port);
        std::this_thread::sleep_for(std::chrono::milliseconds(2000));
        sendATCommand("AT+RECVB=?", serial_port);
        std::this_thread::sleep_for(std::chrono::milliseconds(3000));
        

        // function envia payload ADS-B
        envia_payload_ads_b();

        ciclos++;
    }
    std::cout << "lora_thread " << id << " finalizada." << std::endl;
}

void ADSB_thread(int id) 
{
    std::string response = "";
    bool responseReceived = false;
    static unsigned char contador = 0;
    
    std::cout << "ADSB_thread " << id << " iniciada." << std::endl;
    serialPuts(serial_port_ADSB, "Mauasat Receiving ADSB message...\n");
    response = "";

    while(1)
    {
        char buf[512] = {0};
        char payload[128] = {0};

        while(serialDataAvail(serial_port_ADSB)) 
        {
            char c = serialGetchar(serial_port_ADSB);
            
            if( (contador == 0) && (c != '*'))
            {
                response = "";
            }
            if (c == ';' || c == '\r' || c == '\n' || contador > 100) 
            {
                if (!response.empty()) 
                { 
                    //response += '\r';
                    //response += '\n';
                    responseReceived = true;
                    contador = 0;
                    serialFlush(serial_port_ADSB); 
                    break;
                }
            } 
            else 
            {
                
                if( c != '*')
                {
                    response += c;
                }
                contador++;
                
            }

        }  

        if (responseReceived) 
        {
            responseReceived = false;           
                         
            time_t now = time(NULL);

            // if (should_save_history()) {
            //     resave_and_send_data();
            // }
            
            // if (history_dirty) resave_and_send_data();

            response_ADSB = response;

            if (response_ADSB.length() == 28)
            { // escopo mutex
                std::cout << "Received ADSB: " << response_ADSB << std::endl;
                serialPuts(serial_port_ADSB, "Mauasat Receiving ADSB : ");
                write(serial_port_ADSB, response.c_str(), response.length());
 
                 std::lock_guard<std::mutex> lock(ADSB_messages_mutex);

                int64_t timestamp_adsb = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()
                ).count();

                adsb_messages.push_back({response_ADSB, timestamp_adsb});
                adsb_lora_messages.push_back(response_ADSB);
            }
            response = "";

        } 

    }
    //aqui nao passa 

    std::cout << "ADSB_thread " << id << " finalizada." << std::endl;
}

void backup_thread(int id)
{
    std::cout << "backup_thread " << id << " iniciada." << std::endl;

    const std::string filename = "/home/pi/ADS-B_Rescue/SmartLoraWan/src/can_backup.csv";
    const std::string filename_adsb = "/home/pi/ADS-B_Rescue/SmartLoraWan/src/adsb_backup.csv";
    bool file_initialized = false;
    bool file_initialized_adsb = false;

    while (1)
    {
        { // Escopo mutex
            std::lock_guard<std::mutex> lock(can_messages_mutex);

            if (!can_messages.empty())
            {
                std::ofstream file(filename, std::ios::app);

                if (!file.is_open())
                {
                    std::cerr << "Erro ao abrir " << filename << std::endl;
                }
                else
                {
                    // Write the CSV header if the file is empty.
                    if (!file_initialized)
                    {
                        file.seekp(0, std::ios::end);

                        if (file.tellp() == 0)
                        {
                            file << "ID,Data,Timestamp\n";
                        }

                        file_initialized = true;
                    }

                    for (const CANMessage& message : can_messages)
                    {
                        // printf("ID: %s | Data: %s | Timestamp: %lld\n", message.type.c_str(), message.data.c_str(), static_cast<long long>(message.timestamp));
                        file << message.type << ',' << message.data << ',' << message.timestamp << '\n';
                    }

                    file.flush();

                    if (file.good())
                    {
                        // Remove messages only after a successful write.
                        can_messages.clear();
                    }
                    else
                    {
                        std::cerr << "Erro ao gravar dados no CSV." << std::endl;
                    }
                }
            }
        }

        { // Escopo mutex
            std::lock_guard<std::mutex> lock(ADSB_messages_mutex);

            if (!adsb_messages.empty())
            {
                std::ofstream file(filename_adsb, std::ios::app);

                if (!file.is_open())
                {
                    std::cerr << "Erro ao abrir " << filename_adsb << std::endl;
                }
                else
                {
                    // Write the CSV header if the file is empty.
                    if (!file_initialized_adsb)
                    {
                        file.seekp(0, std::ios::end);

                        if (file.tellp() == 0)
                        {
                            file << "Message,Timestamp\n";
                        }

                        file_initialized_adsb = true;
                    }

                    for (const ADSBMessage& message : adsb_messages)
                    {
                        if (message.message == "00000000000000")
                        {
                            std::cout << "ADS-B vazio... ignorando" << std::endl;
                        }
                        else
                        {
                            file << message.message << ',' << message.timestamp << '\n';
                        }
                    }

                    file.flush();

                    if (file.good())
                    {
                        // Remove messages only after a successful write.
                        adsb_messages.clear();
                    }
                    else
                    {
                        std::cerr << "Erro ao gravar dados no CSV." << std::endl;
                    }
                }
            }
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(2000));
    }

    std::cout << "backup_thread " << id << " finalizada." << std::endl;
}

//fim 
