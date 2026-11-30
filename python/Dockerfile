FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY python/ .

COPY data/ ./data/

# Folder where the generated PNG is written (mount a volume here to read it from the host)
RUN mkdir -p /app/output

ENV PLOT_INTERVAL_SECONDS=300 \
    PLOT_OUTPUT=/app/output/latest_trajectory.png

CMD ["bash", "start.sh"]