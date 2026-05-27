"""
Kafka producer that streams simulated credit card transactions.

Supports two modes:
  - batch: replay historical pickle files at configurable speed
  - live:  generate transactions in real-time using the simulator
"""

import os
import json
import time
import logging
import datetime
import argparse
import pickle
import numpy as np
import pandas as pd
from confluent_kafka import Producer
from confluent_kafka.admin import AdminClient, NewTopic

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
TRANSACTIONS_TOPIC = os.getenv("TRANSACTIONS_TOPIC", "transactions")
SPEED_FACTOR = float(os.getenv("SPEED_FACTOR", "100"))  # 100x faster than real-time
DATA_DIR = os.getenv("DATA_DIR", "/data/simulated")


def ensure_topic_exists(bootstrap_servers, topic_name, num_partitions=3, replication_factor=1):
    admin = AdminClient({"bootstrap.servers": bootstrap_servers})
    metadata = admin.list_topics(timeout=10)
    if topic_name not in metadata.topics:
        topic = NewTopic(topic_name, num_partitions=num_partitions, replication_factor=replication_factor)
        fs = admin.create_topics([topic])
        for topic, f in fs.items():
            try:
                f.result()
                logger.info(f"Topic '{topic}' created")
            except Exception as e:
                logger.error(f"Failed to create topic '{topic}': {e}")
    else:
        logger.info(f"Topic '{topic_name}' already exists")


def delivery_report(err, msg):
    if err is not None:
        logger.error(f"Delivery failed for record {msg.key()}: {err}")


def serialize_transaction(row):
    record = {
        "TRANSACTION_ID": int(row["TRANSACTION_ID"]),
        "TX_DATETIME": row["TX_DATETIME"].isoformat() if hasattr(row["TX_DATETIME"], "isoformat") else str(row["TX_DATETIME"]),
        "CUSTOMER_ID": int(row["CUSTOMER_ID"]),
        "TERMINAL_ID": int(row["TERMINAL_ID"]),
        "TX_AMOUNT": float(row["TX_AMOUNT"]),
        "TX_TIME_SECONDS": int(row["TX_TIME_SECONDS"]),
        "TX_TIME_DAYS": int(row["TX_TIME_DAYS"]),
        "TX_FRAUD": int(row.get("TX_FRAUD", 0)),
        "TX_FRAUD_SCENARIO": int(row.get("TX_FRAUD_SCENARIO", 0)),
        "produced_at": datetime.datetime.utcnow().isoformat(),
    }
    return json.dumps(record).encode("utf-8")


def produce_batch_mode(producer, data_dir, speed_factor):
    """Replay daily pickle files at speed_factor times real-time speed."""
    pickle_files = sorted([f for f in os.listdir(data_dir) if f.endswith(".pkl")])
    if not pickle_files:
        logger.error(f"No pickle files found in {data_dir}. Run simulator.py first.")
        return

    logger.info(f"Found {len(pickle_files)} daily files to replay (speed={speed_factor}x)")

    for filename in pickle_files:
        filepath = os.path.join(data_dir, filename)
        df = pd.read_pickle(filepath)
        if df.empty:
            continue

        date_str = filename.replace(".pkl", "")
        logger.info(f"Streaming {date_str}: {len(df)} transactions")

        # Sort by time within the day
        df = df.sort_values("TX_TIME_SECONDS").reset_index(drop=True)
        prev_tx_time = None

        for _, row in df.iterrows():
            if prev_tx_time is not None:
                delay_seconds = (row["TX_TIME_SECONDS"] - prev_tx_time) / speed_factor
                if delay_seconds > 0:
                    time.sleep(delay_seconds)
            prev_tx_time = row["TX_TIME_SECONDS"]

            message = serialize_transaction(row)
            producer.produce(
                TRANSACTIONS_TOPIC,
                key=str(row["TRANSACTION_ID"]).encode("utf-8"),
                value=message,
                callback=delivery_report,
            )
            producer.poll(0)

        producer.flush()
        logger.info(f"Completed streaming {date_str}")


def produce_live_mode(producer, customer_profiles_path, terminal_profiles_path):
    """Generate and stream transactions in real-time."""
    from simulator import (
        generate_transactions_table,
        get_list_terminals_within_radius,
    )

    customer_profiles = pd.read_pickle(customer_profiles_path)
    terminal_profiles = pd.read_pickle(terminal_profiles_path)

    x_y_terminals = terminal_profiles[["x_terminal_id", "y_terminal_id"]].values.astype(float)
    if "available_terminals" not in customer_profiles.columns:
        customer_profiles["available_terminals"] = customer_profiles.apply(
            lambda x: get_list_terminals_within_radius(x, x_y_terminals=x_y_terminals, r=5),
            axis=1,
        )

    transaction_id = int(time.time() * 1000)
    day = 0

    while True:
        start_date = datetime.datetime.utcnow().strftime("%Y-%m-%d")
        logger.info(f"Generating transactions for {start_date}")

        transactions_df = customer_profiles.groupby("CUSTOMER_ID").apply(
            lambda x: generate_transactions_table(x.iloc[0], start_date=start_date, nb_days=1)
        ).reset_index(drop=True)

        transactions_df = transactions_df.sort_values("TX_TIME_SECONDS").reset_index(drop=True)
        transactions_df["TRANSACTION_ID"] = range(transaction_id, transaction_id + len(transactions_df))
        transactions_df["TX_TIME_DAYS"] = day
        transactions_df["TX_FRAUD"] = 0
        transactions_df["TX_FRAUD_SCENARIO"] = 0

        transaction_id += len(transactions_df)
        day += 1

        for _, row in transactions_df.iterrows():
            message = serialize_transaction(row)
            producer.produce(
                TRANSACTIONS_TOPIC,
                key=str(row["TRANSACTION_ID"]).encode("utf-8"),
                value=message,
                callback=delivery_report,
            )
            producer.poll(0)
            time.sleep(0.01)

        producer.flush()
        logger.info(f"Produced {len(transactions_df)} live transactions")
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description="Fraud Detection Kafka Producer")
    parser.add_argument("--mode", choices=["batch", "live"], default="batch")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--speed-factor", type=float, default=SPEED_FACTOR)
    args = parser.parse_args()

    ensure_topic_exists(KAFKA_BOOTSTRAP_SERVERS, TRANSACTIONS_TOPIC)
    ensure_topic_exists(KAFKA_BOOTSTRAP_SERVERS, "fraud-alerts")

    producer_config = {
        "bootstrap.servers": KAFKA_BOOTSTRAP_SERVERS,
        "acks": "all",
        "retries": 5,
        "batch.size": 16384,
        "linger.ms": 5,
        "compression.type": "snappy",
    }
    producer = Producer(producer_config)

    logger.info(f"Starting producer in {args.mode} mode → {TRANSACTIONS_TOPIC}")

    try:
        if args.mode == "batch":
            produce_batch_mode(producer, args.data_dir, args.speed_factor)
        else:
            produce_live_mode(
                producer,
                customer_profiles_path="/data/customer_profiles.pkl",
                terminal_profiles_path="/data/terminal_profiles.pkl",
            )
    except KeyboardInterrupt:
        logger.info("Producer stopped.")
    finally:
        producer.flush()


if __name__ == "__main__":
    main()
