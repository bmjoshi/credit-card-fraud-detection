"""
Fraud Detection Pipeline DAG

Orchestrates the daily end-to-end fraud detection pipeline:
  1. Generate today's simulated transactions
  2. Compute daily aggregate statistics
  3. Monitor fraud patterns and alert if thresholds shift
  4. Send notification if anomalous patterns detected

Runs daily at 01:00 UTC.
"""

from datetime import datetime, timedelta
import os
import json
import logging

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.providers.postgres.hooks.postgres import PostgresHook
from airflow.providers.postgres.operators.postgres import PostgresOperator
from airflow.utils.dates import days_ago

logger = logging.getLogger(__name__)

FRAUD_RATE_ALERT_THRESHOLD = float(os.getenv("FRAUD_RATE_ALERT_THRESHOLD", "2.0"))   # 2x baseline
DAILY_TRANSACTION_MIN = int(os.getenv("DAILY_TRANSACTION_MIN", "100"))

default_args = {
    "owner": "fraud-detection",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
}

dag = DAG(
    "fraud_detection_pipeline",
    default_args=default_args,
    description="Daily fraud detection pipeline: generate data, compute stats, monitor patterns",
    schedule_interval="0 1 * * *",
    start_date=days_ago(1),
    catchup=False,
    tags=["fraud-detection", "daily"],
)


def generate_daily_data(**context):
    """Run the simulator to produce today's transactions into the data directory."""
    import subprocess
    import sys

    run_date = context["ds"]
    logger.info(f"Generating simulated data for {run_date}")

    result = subprocess.run(
        [
            sys.executable, "/opt/airflow/scripts/generate_day.py",
            "--date", run_date,
            "--output-dir", "/data/simulated",
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(f"Data generation failed:\n{result.stderr}")

    logger.info(result.stdout)
    return f"Generated data for {run_date}"


def compute_daily_stats(**context):
    """Aggregate today's scored transactions into daily_stats table."""
    run_date = context["ds"]
    hook = PostgresHook(postgres_conn_id="fraud_detection_db")

    upsert_sql = """
    INSERT INTO daily_stats (
        stat_date,
        total_transactions,
        total_frauds_detected,
        total_frauds_actual,
        fraud_rate_detected,
        fraud_rate_actual,
        avg_tx_amount,
        avg_fraud_amount,
        precision_score,
        recall_score
    )
    SELECT
        DATE(tx_datetime)                                               AS stat_date,
        COUNT(*)                                                        AS total_transactions,
        SUM(is_fraud_predicted)                                         AS total_frauds_detected,
        SUM(tx_fraud)                                                   AS total_frauds_actual,
        ROUND(AVG(is_fraud_predicted::float)::numeric, 6)              AS fraud_rate_detected,
        ROUND(AVG(tx_fraud::float)::numeric, 6)                        AS fraud_rate_actual,
        ROUND(AVG(tx_amount)::numeric, 2)                              AS avg_tx_amount,
        ROUND(AVG(CASE WHEN tx_fraud = 1 THEN tx_amount END)::numeric, 2) AS avg_fraud_amount,
        ROUND(
            CASE WHEN SUM(is_fraud_predicted) = 0 THEN 0
                 ELSE SUM(CASE WHEN is_fraud_predicted=1 AND tx_fraud=1 THEN 1 ELSE 0 END)::float
                      / NULLIF(SUM(is_fraud_predicted), 0)
            END::numeric, 4
        )                                                               AS precision_score,
        ROUND(
            CASE WHEN SUM(tx_fraud) = 0 THEN 0
                 ELSE SUM(CASE WHEN is_fraud_predicted=1 AND tx_fraud=1 THEN 1 ELSE 0 END)::float
                      / NULLIF(SUM(tx_fraud), 0)
            END::numeric, 4
        )                                                               AS recall_score
    FROM transactions_scored
    WHERE DATE(tx_datetime) = %(run_date)s
    GROUP BY DATE(tx_datetime)
    ON CONFLICT (stat_date) DO UPDATE SET
        total_transactions    = EXCLUDED.total_transactions,
        total_frauds_detected = EXCLUDED.total_frauds_detected,
        total_frauds_actual   = EXCLUDED.total_frauds_actual,
        fraud_rate_detected   = EXCLUDED.fraud_rate_detected,
        fraud_rate_actual     = EXCLUDED.fraud_rate_actual,
        avg_tx_amount         = EXCLUDED.avg_tx_amount,
        avg_fraud_amount      = EXCLUDED.avg_fraud_amount,
        precision_score       = EXCLUDED.precision_score,
        recall_score          = EXCLUDED.recall_score;
    """
    hook.run(upsert_sql, parameters={"run_date": run_date})
    logger.info(f"Daily stats computed for {run_date}")


def check_pattern_shift(**context):
    """Compare today's fraud rate to the 7-day rolling baseline."""
    run_date = context["ds"]
    hook = PostgresHook(postgres_conn_id="fraud_detection_db")

    today_row = hook.get_first(
        "SELECT fraud_rate_detected, total_transactions FROM daily_stats WHERE stat_date = %s",
        parameters=(run_date,),
    )
    if not today_row or today_row[1] < DAILY_TRANSACTION_MIN:
        logger.info("Not enough data to evaluate pattern shift.")
        return "skip_alert"

    today_rate = float(today_row[0] or 0)

    baseline_row = hook.get_first(
        """
        SELECT AVG(fraud_rate_detected)
        FROM daily_stats
        WHERE stat_date BETWEEN %s::date - INTERVAL '8 days' AND %s::date - INTERVAL '1 day'
        """,
        parameters=(run_date, run_date),
    )
    baseline_rate = float(baseline_row[0] or today_rate)

    if baseline_rate == 0:
        logger.info("Baseline rate is zero; skipping shift detection.")
        return "skip_alert"

    deviation = today_rate / baseline_rate
    severity = "low"
    if deviation >= FRAUD_RATE_ALERT_THRESHOLD * 2:
        severity = "high"
    elif deviation >= FRAUD_RATE_ALERT_THRESHOLD:
        severity = "medium"
    else:
        logger.info(f"Fraud rate stable: {today_rate:.4f} vs baseline {baseline_rate:.4f}")
        return "skip_alert"

    message = (
        f"Fraud rate spike detected on {run_date}: "
        f"{today_rate:.4f} (current) vs {baseline_rate:.4f} (7d baseline), "
        f"deviation: {deviation:.2f}x — severity: {severity.upper()}"
    )
    logger.warning(message)

    insert_sql = """
    INSERT INTO pattern_shift_alerts
        (alert_date, metric_name, baseline_value, current_value, deviation_pct, severity, message)
    VALUES (%s, 'fraud_rate_detected', %s, %s, %s, %s, %s)
    """
    hook.run(insert_sql, parameters=(
        run_date, baseline_rate, today_rate,
        round((deviation - 1) * 100, 2), severity, message,
    ))

    context["ti"].xcom_push(key="alert_severity", value=severity)
    context["ti"].xcom_push(key="alert_message", value=message)
    return "send_alert"


def send_alert(**context):
    """Send notification when fraud patterns shift significantly."""
    ti = context["ti"]
    severity = ti.xcom_pull(task_ids="check_pattern_shift", key="alert_severity")
    message = ti.xcom_pull(task_ids="check_pattern_shift", key="alert_message")

    logger.warning(f"[{severity.upper()} ALERT] {message}")

    # Extend here: send Slack/PagerDuty/email notification
    # Example: requests.post(SLACK_WEBHOOK_URL, json={"text": f":warning: {message}"})
    logger.info("Alert notification sent (extend with Slack/email/PagerDuty).")


# ── Task definitions ──────────────────────────────────────────

t_start = EmptyOperator(task_id="start", dag=dag)

t_generate = PythonOperator(
    task_id="generate_daily_data",
    python_callable=generate_daily_data,
    dag=dag,
)

t_stats = PythonOperator(
    task_id="compute_daily_stats",
    python_callable=compute_daily_stats,
    dag=dag,
)

t_check_pattern = BranchPythonOperator(
    task_id="check_pattern_shift",
    python_callable=check_pattern_shift,
    dag=dag,
)

t_send_alert = PythonOperator(
    task_id="send_alert",
    python_callable=send_alert,
    dag=dag,
)

t_skip_alert = EmptyOperator(task_id="skip_alert", dag=dag)

t_end = EmptyOperator(
    task_id="end",
    trigger_rule="none_failed_min_one_success",
    dag=dag,
)

# ── DAG edges ─────────────────────────────────────────────────
t_start >> t_generate >> t_stats >> t_check_pattern
t_check_pattern >> [t_send_alert, t_skip_alert]
t_send_alert >> t_end
t_skip_alert >> t_end
