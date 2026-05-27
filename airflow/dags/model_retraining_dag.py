"""
Model Retraining DAG

Runs daily at 02:00 UTC to:
  1. Extract training data from the last N days of scored transactions
  2. Run feature engineering
  3. Train a new Random Forest model
  4. Evaluate it against the current production model
  5. Promote new model only if it improves Average Precision
  6. Record metrics in model_metrics table
  7. Trigger alert if model quality degrades
"""

from datetime import datetime, timedelta
import os
import json
import logging
import shutil

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.providers.postgres.hooks.postgres import PostgresHook
from airflow.utils.dates import days_ago

logger = logging.getLogger(__name__)

MODEL_DIR = os.getenv("MODEL_DIR", "/models")
CANDIDATE_DIR = os.getenv("CANDIDATE_DIR", "/models/candidate")
DATA_DIR = os.getenv("SIMULATED_DATA_DIR", "/data/simulated")
MIN_AVG_PRECISION = float(os.getenv("MIN_AVG_PRECISION", "0.3"))
IMPROVEMENT_THRESHOLD = float(os.getenv("IMPROVEMENT_THRESHOLD", "0.01"))

default_args = {
    "owner": "fraud-detection",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
    "email_on_failure": False,
}

dag = DAG(
    "model_retraining",
    default_args=default_args,
    description="Daily model retraining: train, evaluate, promote, and record metrics",
    schedule_interval="0 2 * * *",
    start_date=days_ago(1),
    catchup=False,
    tags=["fraud-detection", "ml", "retraining"],
)


def train_candidate_model(**context):
    """Train a new candidate model on the latest data window."""
    import sys
    sys.path.insert(0, "/opt/spark/src")

    from model_trainer import train_model

    os.makedirs(CANDIDATE_DIR, exist_ok=True)

    run_date = context["ds"]
    logger.info(f"Training candidate model with data up to {run_date}")

    metrics = train_model(
        data_dir=DATA_DIR,
        model_dir=CANDIDATE_DIR,
        end_date=run_date,
    )

    context["ti"].xcom_push(key="candidate_metrics", value=metrics)
    logger.info(f"Candidate model trained: {metrics}")
    return metrics


def evaluate_and_promote(**context):
    """Compare candidate vs production; promote if candidate is better."""
    ti = context["ti"]
    candidate_metrics = ti.xcom_pull(task_ids="train_candidate_model", key="candidate_metrics")

    if candidate_metrics is None:
        raise ValueError("No candidate metrics found in XCom")

    candidate_ap = candidate_metrics.get("avg_precision", 0.0)

    prod_metrics_path = os.path.join(MODEL_DIR, "metrics.json")
    if os.path.exists(prod_metrics_path):
        with open(prod_metrics_path) as f:
            prod_metrics = json.load(f)
        prod_ap = prod_metrics.get("avg_precision", 0.0)
    else:
        prod_ap = 0.0
        logger.info("No production model found – promoting candidate immediately.")

    logger.info(f"Candidate AP: {candidate_ap:.4f} | Production AP: {prod_ap:.4f}")

    if candidate_ap >= prod_ap + IMPROVEMENT_THRESHOLD or prod_ap == 0.0:
        # Promote candidate → production
        for filename in ["fraud_model.pkl", "scaler.pkl", "metrics.json"]:
            src = os.path.join(CANDIDATE_DIR, filename)
            dst = os.path.join(MODEL_DIR, filename)
            if os.path.exists(src):
                shutil.copy2(src, dst)
        logger.info(f"Promoted candidate model (AP {candidate_ap:.4f} > {prod_ap:.4f})")
        promoted = True
    else:
        logger.info(f"Candidate not promoted (AP {candidate_ap:.4f} ≤ {prod_ap:.4f})")
        promoted = False

    ti.xcom_push(key="promoted", value=promoted)
    ti.xcom_push(key="candidate_ap", value=candidate_ap)
    ti.xcom_push(key="prod_ap", value=prod_ap)

    if candidate_ap < MIN_AVG_PRECISION:
        return "alert_model_degraded"
    return "record_metrics"


def record_metrics(**context):
    """Persist model metrics to PostgreSQL."""
    ti = context["ti"]
    candidate_metrics = ti.xcom_pull(task_ids="train_candidate_model", key="candidate_metrics")

    if not candidate_metrics:
        return

    hook = PostgresHook(postgres_conn_id="fraud_detection_db")
    hook.run(
        """
        INSERT INTO model_metrics (
            model_version, training_window_days, n_train, n_test,
            fraud_rate, auc_roc, avg_precision, card_precision_100, trained_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        parameters=(
            context["ds"],
            60,
            candidate_metrics.get("n_train"),
            candidate_metrics.get("n_test"),
            candidate_metrics.get("fraud_rate"),
            candidate_metrics.get("auc_roc"),
            candidate_metrics.get("avg_precision"),
            candidate_metrics.get("card_precision_100"),
            candidate_metrics.get("trained_at"),
        ),
    )
    logger.info("Model metrics recorded to PostgreSQL")


def alert_model_degraded(**context):
    """Trigger alert when model performance falls below threshold."""
    ti = context["ti"]
    candidate_ap = ti.xcom_pull(task_ids="evaluate_and_promote", key="candidate_ap")
    message = (
        f"Model quality degraded on {context['ds']}: "
        f"Average Precision = {candidate_ap:.4f} (threshold: {MIN_AVG_PRECISION:.4f}). "
        "Manual review required."
    )
    logger.error(message)

    hook = PostgresHook(postgres_conn_id="fraud_detection_db")
    hook.run(
        """
        INSERT INTO pattern_shift_alerts
            (alert_date, metric_name, baseline_value, current_value, deviation_pct, severity, message)
        VALUES (%s, 'model_avg_precision', %s, %s, %s, 'high', %s)
        """,
        parameters=(
            context["ds"],
            MIN_AVG_PRECISION,
            candidate_ap,
            round((MIN_AVG_PRECISION - candidate_ap) / MIN_AVG_PRECISION * 100, 2),
            message,
        ),
    )


# ── Task definitions ──────────────────────────────────────────

t_start = EmptyOperator(task_id="start", dag=dag)

t_train = PythonOperator(
    task_id="train_candidate_model",
    python_callable=train_candidate_model,
    dag=dag,
)

t_evaluate = BranchPythonOperator(
    task_id="evaluate_and_promote",
    python_callable=evaluate_and_promote,
    dag=dag,
)

t_record_metrics = PythonOperator(
    task_id="record_metrics",
    python_callable=record_metrics,
    dag=dag,
)

t_alert_degraded = PythonOperator(
    task_id="alert_model_degraded",
    python_callable=alert_model_degraded,
    dag=dag,
)

t_end = EmptyOperator(
    task_id="end",
    trigger_rule="none_failed_min_one_success",
    dag=dag,
)

# ── DAG edges ─────────────────────────────────────────────────
t_start >> t_train >> t_evaluate
t_evaluate >> [t_record_metrics, t_alert_degraded]
t_record_metrics >> t_end
t_alert_degraded >> t_end
