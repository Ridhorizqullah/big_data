FROM python:3.10-slim

# Install OpenJDK 17 required by Apache Spark
RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-17-jre-headless \
    procps \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PYSPARK_MODEL_DIR=/app/saved_models/v2
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY inference_service/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY inference_service/ /app/
# Mount or copy saved_models/v2 during build/deploy
# COPY saved_models/v2 /app/saved_models/v2

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
