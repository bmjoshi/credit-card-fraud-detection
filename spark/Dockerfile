FROM bitnami/spark:3.5

USER root

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip wget && \
    rm -rf /var/lib/apt/lists/*

# Download PostgreSQL JDBC driver and Kafka connector for Spark
RUN wget -q -P /opt/bitnami/spark/jars/ \
    https://jdbc.postgresql.org/download/postgresql-42.7.1.jar && \
    wget -q -P /opt/bitnami/spark/jars/ \
    https://repo1.maven.org/maven2/org/apache/spark/spark-sql-kafka-0-10_2.12/3.5.0/spark-sql-kafka-0-10_2.12-3.5.0.jar && \
    wget -q -P /opt/bitnami/spark/jars/ \
    https://repo1.maven.org/maven2/org/apache/kafka/kafka-clients/3.5.1/kafka-clients-3.5.1.jar && \
    wget -q -P /opt/bitnami/spark/jars/ \
    https://repo1.maven.org/maven2/org/apache/spark/spark-token-provider-kafka-0-10_2.12/3.5.0/spark-token-provider-kafka-0-10_2.12-3.5.0.jar && \
    wget -q -P /opt/bitnami/spark/jars/ \
    https://repo1.maven.org/maven2/org/apache/commons/commons-pool2/2.12.0/commons-pool2-2.12.0.jar

WORKDIR /opt/spark/src

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY fraud_detector.py preprocessing.py model_trainer.py ./

ENV PYTHONUNBUFFERED=1 \
    PYSPARK_PYTHON=python3

USER 1001
