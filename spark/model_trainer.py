"""
Offline model training script.

Loads simulated daily pickle files, applies feature engineering,
trains a Random Forest classifier, evaluates it, and saves the model.
Called by the Airflow retraining DAG.
"""

import os
import glob
import logging
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    classification_report,
)

import sys
sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import compute_features, FEATURE_COLUMNS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = os.getenv("SIMULATED_DATA_DIR", "/data/simulated")
MODEL_DIR = os.getenv("MODEL_DIR", "/models")
TRAINING_WINDOW_DAYS = int(os.getenv("TRAINING_WINDOW_DAYS", "60"))
DELAY_DAYS = int(os.getenv("DELAY_DAYS", "7"))  # label delay (feedback loop)


def load_data_window(data_dir, end_date=None, window_days=60, delay_days=7):
    """Load transactions from a rolling window of daily pickle files."""
    if end_date is None:
        end_date = datetime.today()
    elif isinstance(end_date, str):
        end_date = datetime.strptime(end_date, "%Y-%m-%d")

    start_date = end_date - timedelta(days=window_days + delay_days)

    files = sorted(glob.glob(os.path.join(data_dir, "*.pkl")))
    frames = []
    for f in files:
        date_str = os.path.basename(f).replace(".pkl", "")
        try:
            file_date = datetime.strptime(date_str, "%Y-%m-%d")
        except ValueError:
            continue
        if start_date <= file_date <= end_date - timedelta(days=delay_days):
            frames.append(pd.read_pickle(f))

    if not frames:
        raise ValueError(f"No data found in {data_dir} for the requested window")

    df = pd.concat(frames, ignore_index=True)
    logger.info(f"Loaded {len(df)} transactions from {len(frames)} files")
    return df


def card_precision_at_k(predictions_df, top_k, random_state=0):
    """
    Card-level precision@k: among the top-k predicted fraudulent cards,
    how many actually had at least one fraudulent transaction.
    """
    predictions_df = predictions_df.copy()
    predictions_df["predicted_fraud"] = predictions_df["fraud_probability"] >= 0.5

    card_level = predictions_df.groupby("CUSTOMER_ID").agg(
        predicted_fraud=("predicted_fraud", "max"),
        actual_fraud=("TX_FRAUD", "max"),
        fraud_probability=("fraud_probability", "max"),
    ).reset_index()

    top_k_cards = card_level.nlargest(top_k, "fraud_probability")
    precision = top_k_cards["actual_fraud"].sum() / top_k
    return precision


def train_model(data_dir=DATA_DIR, model_dir=MODEL_DIR, end_date=None):
    os.makedirs(model_dir, exist_ok=True)

    logger.info("Loading training data...")
    df = load_data_window(data_dir, end_date=end_date, window_days=TRAINING_WINDOW_DAYS, delay_days=DELAY_DAYS)

    logger.info("Computing features...")
    df = compute_features(df)

    df = df.dropna(subset=FEATURE_COLUMNS + ["TX_FRAUD"])
    X = df[FEATURE_COLUMNS].values
    y = df["TX_FRAUD"].values

    logger.info(f"Dataset: {len(X)} samples, {y.sum()} frauds ({y.mean():.4f} rate)")

    # Temporal train/test split: last 10% of days as test set
    test_split_day = int(df["TX_TIME_DAYS"].max() * 0.9)
    train_mask = df["TX_TIME_DAYS"] <= test_split_day
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[~train_mask], y[~train_mask]
    test_df = df[~train_mask].copy()

    logger.info(f"Train: {len(X_train)}, Test: {len(X_test)}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Random Forest (primary model)
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=10,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train_scaled, y_train)

    # Evaluation
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    test_df["fraud_probability"] = y_prob

    auc_roc = roc_auc_score(y_test, y_prob)
    avg_precision = average_precision_score(y_test, y_prob)
    cp_100 = card_precision_at_k(test_df, top_k=100)

    logger.info("=== Model Evaluation ===")
    logger.info(f"AUC-ROC:              {auc_roc:.4f}")
    logger.info(f"Average Precision:    {avg_precision:.4f}")
    logger.info(f"Card Precision@100:   {cp_100:.4f}")
    logger.info(f"\n{classification_report(y_test, y_prob >= 0.5, digits=4)}")

    metrics = {
        "auc_roc": auc_roc,
        "avg_precision": avg_precision,
        "card_precision_100": cp_100,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "fraud_rate": float(y.mean()),
        "trained_at": datetime.utcnow().isoformat(),
        "feature_columns": FEATURE_COLUMNS,
    }

    # Save model artifacts
    model_path = os.path.join(model_dir, "fraud_model.pkl")
    scaler_path = os.path.join(model_dir, "scaler.pkl")
    metrics_path = os.path.join(model_dir, "metrics.json")

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    import json
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Model saved to {model_path}")
    logger.info(f"Scaler saved to {scaler_path}")
    logger.info(f"Metrics saved to {metrics_path}")

    return metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--model-dir", default=MODEL_DIR)
    parser.add_argument("--end-date", default=None)
    args = parser.parse_args()

    train_model(data_dir=args.data_dir, model_dir=args.model_dir, end_date=args.end_date)
