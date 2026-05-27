"""
Feature engineering for fraud detection.

Computes features from raw transaction data that are meaningful for
distinguishing fraudulent from legitimate transactions. Designed to be
called both during offline model training and online Spark streaming.
"""

import pandas as pd
import numpy as np


def is_weekend(tx_datetime):
    return int(tx_datetime.weekday() >= 5)


def is_night(tx_time_seconds):
    # Night = between 10 PM (79200s) and 6 AM (21600s)
    return int(tx_time_seconds <= 21600 or tx_time_seconds >= 79200)


def get_customer_spending_features(customer_transactions, windows_size_in_days, feature_name):
    """
    For each transaction, compute:
      - nb_tx_window: number of transactions in the preceding window
      - avg_amount_window: average transaction amount in the preceding window

    customer_transactions must be sorted by TX_DATETIME.
    """
    customer_transactions = customer_transactions.sort_values("TX_DATETIME")

    # Index by datetime for rolling window
    customer_transactions.index = customer_transactions.TX_DATETIME

    spend_features = customer_transactions["TX_AMOUNT"].rolling(
        f"{windows_size_in_days}D"
    ).agg(["count", "mean"])
    spend_features.columns = [
        f"CUSTOMER_NB_TX_{feature_name}_WINDOW",
        f"CUSTOMER_AVG_AMOUNT_{feature_name}_WINDOW",
    ]

    # Shift by 1 to avoid including the current transaction
    spend_features = spend_features.shift(1)
    customer_transactions = customer_transactions.reset_index(drop=True)
    spend_features = spend_features.reset_index(drop=True)

    return pd.concat([customer_transactions, spend_features], axis=1)


def get_terminal_risk_features(terminal_transactions, windows_size_in_days, feature_name):
    """
    For each transaction on a terminal, compute the terminal's fraud risk score
    over preceding windows:
      - nb_tx_window: transaction count
      - risk_window: fraud rate (smoothed with +1/+2 Laplace)
    """
    terminal_transactions = terminal_transactions.sort_values("TX_DATETIME")
    terminal_transactions.index = terminal_transactions.TX_DATETIME

    nb_tx_per_window = terminal_transactions["TX_FRAUD"].rolling(
        f"{windows_size_in_days}D"
    ).agg("count")

    nb_fraud_per_window = terminal_transactions["TX_FRAUD"].rolling(
        f"{windows_size_in_days}D"
    ).sum()

    risk = (nb_fraud_per_window + 1) / (nb_tx_per_window + 2)

    terminal_transactions[f"TERMINAL_NB_TX_{feature_name}_WINDOW"] = nb_tx_per_window.shift(1)
    terminal_transactions[f"TERMINAL_RISK_{feature_name}_WINDOW"] = risk.shift(1)
    terminal_transactions = terminal_transactions.reset_index(drop=True)

    return terminal_transactions


def compute_features(transactions_df):
    """
    Full feature engineering pipeline. Input must contain TX_FRAUD column (training).
    For inference, set TX_FRAUD=0 (placeholder).
    Returns enriched DataFrame with all features.
    """
    transactions_df = transactions_df.copy()
    transactions_df["TX_DURING_WEEKEND"] = transactions_df["TX_DATETIME"].apply(is_weekend)
    transactions_df["TX_DURING_NIGHT"] = transactions_df["TX_TIME_SECONDS"].apply(is_night)

    # Customer spending features: 1-day, 7-day, 30-day windows
    enriched = []
    for customer_id, group in transactions_df.groupby("CUSTOMER_ID"):
        group = get_customer_spending_features(group, 1, "1DAY")
        group = get_customer_spending_features(group, 7, "7DAY")
        group = get_customer_spending_features(group, 30, "30DAY")
        enriched.append(group)

    transactions_df = pd.concat(enriched, ignore_index=True)

    # Terminal risk features: 1-day, 7-day, 30-day windows
    enriched = []
    for terminal_id, group in transactions_df.groupby("TERMINAL_ID"):
        group = get_terminal_risk_features(group, 1, "1DAY")
        group = get_terminal_risk_features(group, 7, "7DAY")
        group = get_terminal_risk_features(group, 30, "30DAY")
        enriched.append(group)

    transactions_df = pd.concat(enriched, ignore_index=True)

    # Fill NaN from rolling windows with zeros (first transaction has no history)
    window_cols = [c for c in transactions_df.columns if "WINDOW" in c]
    transactions_df[window_cols] = transactions_df[window_cols].fillna(0)

    return transactions_df


FEATURE_COLUMNS = [
    "TX_AMOUNT",
    "TX_DURING_WEEKEND",
    "TX_DURING_NIGHT",
    "CUSTOMER_NB_TX_1DAY_WINDOW",
    "CUSTOMER_AVG_AMOUNT_1DAY_WINDOW",
    "CUSTOMER_NB_TX_7DAY_WINDOW",
    "CUSTOMER_AVG_AMOUNT_7DAY_WINDOW",
    "CUSTOMER_NB_TX_30DAY_WINDOW",
    "CUSTOMER_AVG_AMOUNT_30DAY_WINDOW",
    "TERMINAL_NB_TX_1DAY_WINDOW",
    "TERMINAL_RISK_1DAY_WINDOW",
    "TERMINAL_NB_TX_7DAY_WINDOW",
    "TERMINAL_RISK_7DAY_WINDOW",
    "TERMINAL_NB_TX_30DAY_WINDOW",
    "TERMINAL_RISK_30DAY_WINDOW",
]
