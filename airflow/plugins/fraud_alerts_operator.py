"""
Custom Airflow operator for fraud alert threshold monitoring.

FraudAlertThresholdOperator queries daily_stats and pattern_shift_alerts,
evaluates configurable thresholds, and records alerts with severity levels.
"""

from datetime import datetime, timedelta
from typing import Optional
import logging

from airflow.models import BaseOperator
from airflow.providers.postgres.hooks.postgres import PostgresHook
from airflow.utils.decorators import apply_defaults

logger = logging.getLogger(__name__)


class FraudAlertThresholdOperator(BaseOperator):
    """
    Monitors fraud detection metrics against configurable thresholds.

    Parameters
    ----------
    postgres_conn_id : str
        Airflow connection ID for the fraud detection PostgreSQL database.
    fraud_rate_threshold : float
        If today's fraud rate exceeds baseline × this multiplier, raise alert.
    precision_min : float
        Minimum acceptable precision score; alert if below.
    recall_min : float
        Minimum acceptable recall score; alert if below.
    lookback_days : int
        Number of days used to compute the baseline.
    run_date : str
        Date to evaluate (YYYY-MM-DD). Defaults to ds template variable.
    """

    template_fields = ("run_date",)

    @apply_defaults
    def __init__(
        self,
        postgres_conn_id: str = "fraud_detection_db",
        fraud_rate_threshold: float = 2.0,
        precision_min: float = 0.5,
        recall_min: float = 0.3,
        lookback_days: int = 7,
        run_date: str = "{{ ds }}",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.postgres_conn_id = postgres_conn_id
        self.fraud_rate_threshold = fraud_rate_threshold
        self.precision_min = precision_min
        self.recall_min = recall_min
        self.lookback_days = lookback_days
        self.run_date = run_date

    def execute(self, context):
        hook = PostgresHook(postgres_conn_id=self.postgres_conn_id)
        alerts_raised = []

        # Fetch today's stats
        today = hook.get_first(
            """
            SELECT fraud_rate_detected, fraud_rate_actual, precision_score, recall_score,
                   total_transactions, total_frauds_detected
            FROM daily_stats
            WHERE stat_date = %s
            """,
            parameters=(self.run_date,),
        )

        if not today or today[4] == 0:
            self.log.info(f"No data for {self.run_date}, skipping threshold check.")
            return alerts_raised

        fraud_rate, actual_rate, precision, recall, total_tx, total_frauds = today

        # Baseline: rolling average over lookback window
        baseline = hook.get_first(
            """
            SELECT AVG(fraud_rate_detected), AVG(precision_score), AVG(recall_score)
            FROM daily_stats
            WHERE stat_date BETWEEN %s::date - INTERVAL '%s days' AND %s::date - INTERVAL '1 day'
            """,
            parameters=(self.run_date, self.lookback_days, self.run_date),
        )
        baseline_rate = float(baseline[0] or fraud_rate)
        baseline_precision = float(baseline[1] or precision)
        baseline_recall = float(baseline[2] or recall)

        checks = [
            {
                "metric": "fraud_rate_detected",
                "current": float(fraud_rate or 0),
                "baseline": baseline_rate,
                "condition": (baseline_rate > 0 and float(fraud_rate or 0) / baseline_rate >= self.fraud_rate_threshold),
                "severity": "high",
                "message_tpl": "Fraud rate {current:.4f} is {ratio:.1f}x the {lookback}d baseline ({baseline:.4f})",
            },
            {
                "metric": "precision_score",
                "current": float(precision or 0),
                "baseline": self.precision_min,
                "condition": float(precision or 0) < self.precision_min,
                "severity": "medium",
                "message_tpl": "Precision {current:.4f} is below minimum threshold ({baseline:.4f})",
            },
            {
                "metric": "recall_score",
                "current": float(recall or 0),
                "baseline": self.recall_min,
                "condition": float(recall or 0) < self.recall_min,
                "severity": "medium",
                "message_tpl": "Recall {current:.4f} is below minimum threshold ({baseline:.4f})",
            },
        ]

        for check in checks:
            if check["condition"]:
                ratio = (
                    check["current"] / check["baseline"]
                    if check["baseline"] > 0 else float("inf")
                )
                msg = check["message_tpl"].format(
                    current=check["current"],
                    baseline=check["baseline"],
                    ratio=ratio,
                    lookback=self.lookback_days,
                )
                self.log.warning(f"[{check['severity'].upper()}] {msg}")

                hook.run(
                    """
                    INSERT INTO pattern_shift_alerts
                        (alert_date, metric_name, baseline_value, current_value,
                         deviation_pct, severity, message)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    parameters=(
                        self.run_date,
                        check["metric"],
                        check["baseline"],
                        check["current"],
                        round(abs(check["current"] - check["baseline"]) / max(check["baseline"], 1e-9) * 100, 2),
                        check["severity"],
                        msg,
                    ),
                )
                alerts_raised.append({"metric": check["metric"], "severity": check["severity"], "message": msg})

        self.log.info(
            f"Threshold check for {self.run_date}: {len(alerts_raised)} alert(s) raised "
            f"({total_tx} transactions, {total_frauds} detected frauds)"
        )
        return alerts_raised
