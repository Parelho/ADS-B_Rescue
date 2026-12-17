# Search and Rescue with ADS-B

An aircraft trajectory prediction and Search and Rescue (SAR) support system based on Automatic Dependent Surveillance–Broadcast (ADS-B) data. The software processes aircraft position reports, reconstructs flight trajectories, predicts future aircraft positions using machine learning, and estimates potential search areas in the event of communication loss.

![Search and Rescue area](assets/S&R.jpeg)

## Project Overview

This project was developed as part of the aerospace engineering activities of the **SpaceM team at Instituto Mauá de Tecnologia**, focusing on aircraft surveillance through nanosatellite-based ADS-B data reception.

The software provides an end-to-end processing pipeline, from raw ADS-B message decoding to trajectory visualization and search area estimation. It combines data processing, cloud storage, machine learning, and geospatial visualization to support aircraft monitoring and Search and Rescue operations.

The project was presented at **CubeDesign 2026**, an aerospace engineering competition organized in Argentina, where the **SpaceM team from Instituto Mauá de Tecnologia achieved 1st place**.

## Key Features

- **ADS-B Message Decoding:** Processes raw ADS-B messages to extract aircraft identification, position, altitude, velocity, and other flight information.
- **Trajectory Reconstruction:** Organizes decoded messages into chronological flight trajectories, enabling historical flight analysis.
- **Machine Learning Prediction:** Uses Ridge Regression models to estimate future aircraft positions based on previously observed flight data.
- **Search and Rescue Estimation:** Projects possible aircraft locations after communication loss, helping define potential search areas based on predicted trajectories and aircraft flight characteristics.
- **Interactive Map Visualization:** Displays aircraft positions, historical trajectories, predicted routes, and estimated search areas through an interactive web interface.
- **Cloud Data Integration:** Stores and retrieves processed flight information through a cloud-based database, enabling centralized data management and visualization.

## Technologies

- **Python:** ADS-B message decoding, data processing, and machine learning.
- **Scikit-learn:** Ridge Regression models for aircraft trajectory prediction.
- **React.js:** Interactive frontend and data visualization.
- **Tailwind CSS:** Frontend styling and responsive interface.
- **Leaflet:** Interactive geospatial maps and trajectory visualization.
- **Supabase:** Cloud database and data storage.

## System Architecture

The software follows a processing pipeline:

1. **Data Acquisition:** Receives raw ADS-B messages transmitted by aircraft and collected through the nanosatellite communication infrastructure.
2. **Message Decoding:** Extracts relevant flight information from the received messages.
3. **Data Storage:** Organizes and stores decoded information in a cloud database.
4. **Trajectory Prediction:** Applies machine learning models to historical flight data to estimate future aircraft positions.
5. **Search Area Estimation:** Uses predicted trajectories and aircraft flight characteristics to estimate possible aircraft locations.
6. **Visualization:** Presents flight data, predicted routes, and search areas on an interactive map.

## Competition

**CubeDesign 2026 — 1st Place**

The project was developed and presented by the SpaceM team of Instituto Mauá de Tecnologia, demonstrating an integrated solution for aircraft monitoring using ADS-B technology and nanosatellite communications.

## References

### ADS-B Dataset

Matthias Schäfer, Martin Strohmeier, Vincent Lenders, Ivan Martinovic and Matthias Wilhelm.

"Bringing Up OpenSky: A Large-scale ADS-B Sensor Network for Research."

In Proceedings of the 13th IEEE/ACM International Symposium on Information Processing in Sensor Networks (IPSN), pages 83–94, April 2014.
