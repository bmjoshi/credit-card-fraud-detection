"""
Spark Structured Streaming job for real-time fraud detection.

Pipeline:
  Kafka (transactions) → Spark → ML scoring → PostgreSQL + Kafka (fraud-alerts)

The scikit-learn model is loaded once at the driver, broadcast to workers,
and applied via a Pandas UDF for vectorised inference.
"""

import os
import json
import logging
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField,
    StringType, IntegerType, LongType, DoubleType, TimestampType,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
TRANSACTIONS_TOPIC = os.getenv("TRANSACTIONS_TOPIC", "transactions")
ALERTS_TOPIC = os.getenv("ALERTS_TOPIC", "fraud-alerts")
PG_URL = os.getenv("PG_URL", "jdbc:postgresql://postgres:5432/fraud_detection")
PG_USER = os.getenv("PG_USER", "fraud_user")
PG_PASSWORD = os.getenv("PG_PASSWORD", "fraud_pass")
MODEL_DIR = os.getenv("MODEL_DIR", "/models")
FRAUD_THRESHOLD = float(os.getenv("FRAUD_THRESHOLD", "0.5"))
CHECKPOINT_DIR = os.getenv("CHECKPOINT_DIR", "/tmp/spark-checkpoints")

TRANSACTION_SCHEMA = StructType([
    StructField("TRANSACTION_ID", LongType()),
    StructField("TX_DATETIME", StringType()),
    StructField("CUSTOMER_ID", IntegerType()),
    StructField("TERMINAL_ID", IntegerType()),
    StructField("TX_AMOUNT", DoubleType()),
    StructField("TX_TIME_SECONDS", IntegerType()),
    StructField("TX_TIME_DAYS", IntegerType()),
    StructField("TX_FRAUD", IntegerType()),
    StructField("TX_FRAUD_SCENARIO", IntegerType()),
    StructField("produced_at", StringType()),
])


def load_model_artifacts(model_dir):
    model_path = os.path.join(model_dir, "fraud_model.pkl")
    scaler_path = os.path.join(model_dir, "scaler.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Run model_trainer.py first.")
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    logger.info(f"Loaded model from {model_path}")
    return model, scaler


def build_streaming_features(df):
    """Apply lightweight feature engineering that works on individual rows."""
    df = df.withColumn(
        "TX_DURING_WEEKEND",
        (F.dayofweek(F.to_timestamp("TX_DATETIME")) >= 6).cast(IntegerType()),
    )
    df = df.withColumn(
        "TX_DURING_NIGHT",
        ((F.col("TX_TIME_SECONDS") <= 21600) | (F.col("TX_TIME_SECONDS") >= 79200)).cast(IntegerType()),
    )
    # Historical window features are not computable per-row in a stateless stream;
    # we default them to 0 and let the model handle it via TX_AMOUNT and time features.
    for col_name in [
        "CUSTOMER_NB_TX_1DAY_WINDOW", "CUSTOMER_AVG_AMOUNT_1DAY_WINDOW",
        "CUSTOMER_NB_TX_7DAY_WINDOW", "CUSTOMER_AVG_AMOUNT_7DAY_WINDOW",
        "CUSTOMER_NB_TX_30DAY_WINDOW", "CUSTOMER_AVG_AMOUNT_30DAY_WINDOW",
        "TERMINAL_NB_TX_1DAY_WINDOW", "TERMINAL_RISK_1DAY_WINDOW",
        "TERMINAL_NB_TX_7DAY_WINDOW", "TERMINAL_RISK_7DAY_WINDOW",
        "TERMINAL_NB_TX_30DAY_WINDOW", "TERMINAL_RISK_30DAY_WINDOW",
    ]:
        df = df.withColumn(col_name, F.lit(0.0))
    return df


def make_predict_udf(model, scaler, threshold, feature_columns):
    """Create a Pandas UDF that scores a micro-batch of transactions."""
    from pyspark.sql.functions import pandas_udf

    @pandas_udf("double")
    def predict_fraud_prob(*cols) -> pd.Series:
        X = pd.concat(list(cols), axis=1)
        X.columns = feature_columns
        X_scaled = scaler.transform(X.values)
        proba = model.predict_proba(X_scaled)[:, 1]
        return pd.Series(proba)

    return predict_fraud_prob


def write_to_postgres(df, epoch_id, table_name):
    (
        df.write
        .format("jdbc")
        .option("url", PG_URL)
        .option("dbtable", table_name)
        .option("user", PG_USER)
        .option("password", PG_PASSWORD)
        .option("driver", "org.postgresql.Driver")
        .mode("append")
        .save()
    )


def write_alerts_to_kafka(df, epoch_id):
    alerts = df.filter(F.col("fraud_probability") >= FRAUD_THRESHOLD)
    if alerts.count() == 0:
        return

    alert_json = alerts.select(
        F.to_json(F.struct(
            "TRANSACTION_ID", "TX_DATETIME", "CUSTOMER_ID", "TERMINAL_ID",
            "TX_AMOUNT", "fraud_probability", "TX_FRAUD_SCENARIO", "detected_at",
        )).alias("value"),
        F.col("TRANSACTION_ID").cast(StringType()).alias("key"),
    )

    (
        alert_json.write
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP_SERVERS)
        .option("topic", ALERTS_TOPIC)
        .save()
    )


def process_batch(df, epoch_id, predict_udf, feature_columns):
    """Process one micro-batch: score, write to PG, emit alerts."""
    if df.count() == 0:
        return

    df = df.withColumn("detected_at", F.lit(datetime.utcnow().isoformat()))
    df = df.withColumn(
        "fraud_probability",
        predict_udf(*[F.col(c) for c in feature_columns]),
    )
    df = df.withColumn(
        "is_fraud_predicted",
        (F.col("fraud_probability") >= FRAUD_THRESHOLD).cast(IntegerType()),
    )

    write_to_postgres(df, epoch_id, "transactions_scored")
    write_alerts_to_kafka(df, epoch_id)

    fraud_count = df.filter(F.col("is_fraud_predicted") == 1).count()
    logger.info(f"Epoch {epoch_id}: {df.count()} transactions, {fraud_count} fraud alerts")


def main():
    spark = (
        SparkSession.builder
        .appName("FraudDetector")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.streaming.stopGracefullyOnShutdown", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    model, scaler = load_model_artifacts(MODEL_DIR)

    from preprocessing import FEATURE_COLUMNS
    bc_model = spark.sparkContext.broadcast(model)
    bc_scaler = spark.sparkContext.broadcast(scaler)

    predict_udf = make_predict_udf(
        bc_model.value, bc_scaler.value, FRAUD_THRESHOLD, FEATURE_COLUMNS
    )

    raw_stream = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP_SERVERS)
        .option("subscribe", TRANSACTIONS_TOPIC)
        .option("startingOffsets", "latest")
        .option("failOnDataLoss", "false")
        .load()
    )

    parsed = (
        raw_stream
        .select(F.from_json(F.col("value").cast(StringType()), TRANSACTION_SCHEMA).alias("data"))
        .select("data.*")
    )

    enriched = build_streaming_features(parsed)

    query = (
        enriched.writeStream
        .foreachBatch(
            lambda df, epoch_id: process_batch(df, epoch_id, predict_udf, FEATURE_COLUMNS)
        )
        .option("checkpointLocation", os.path.join(CHECKPOINT_DIR, "fraud_detector"))
        .trigger(processingTime="10 seconds")
        .start()
    )

    logger.info("Fraud detector streaming query started.")
    query.awaitTermination()


if __name__ == "__main__":
    main()
