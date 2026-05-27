#!/usr/bin/env bash
# test_pipeline.sh — Smoke tests for the fraud detection pipeline

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

PASS=0
FAIL=0

check() {
    local name="$1"
    local cmd="$2"
    if eval "$cmd" > /dev/null 2>&1; then
        echo "  [PASS] $name"
        PASS=$((PASS + 1))
    else
        echo "  [FAIL] $name"
        FAIL=$((FAIL + 1))
    fi
}

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo " Fraud Detection System — Pipeline Smoke Tests"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "[Infrastructure]"
check "PostgreSQL reachable"    "docker-compose exec -T postgres pg_isready -U fraud_user -d fraud_detection"
check "Kafka broker up"         "docker-compose exec -T kafka kafka-broker-api-versions --bootstrap-server localhost:9092"
check "Spark master UI reachable" "curl -sf http://localhost:8080"
check "Grafana health"          "curl -sf http://localhost:3000/api/health"
check "Airflow health"          "curl -sf http://localhost:8081/health"

echo ""
echo "[Database Schema]"
check "transactions_scored table exists" \
    "docker-compose exec -T postgres psql -U fraud_user -d fraud_detection -c '\dt transactions_scored' | grep -q transactions_scored"
check "fraud_alerts table exists" \
    "docker-compose exec -T postgres psql -U fraud_user -d fraud_detection -c '\dt fraud_alerts' | grep -q fraud_alerts"
check "daily_stats table exists" \
    "docker-compose exec -T postgres psql -U fraud_user -d fraud_detection -c '\dt daily_stats' | grep -q daily_stats"
check "model_metrics table exists" \
    "docker-compose exec -T postgres psql -U fraud_user -d fraud_detection -c '\dt model_metrics' | grep -q model_metrics"

echo ""
echo "[Kafka Topics]"
check "transactions topic exists" \
    "docker-compose exec -T kafka kafka-topics --bootstrap-server localhost:9092 --list | grep -q transactions"
check "fraud-alerts topic exists" \
    "docker-compose exec -T kafka kafka-topics --bootstrap-server localhost:9092 --list | grep -q fraud-alerts"

echo ""
echo "[Model Artifacts]"
check "fraud_model.pkl exists" \
    "docker-compose exec -T fraud-detector test -f /models/fraud_model.pkl"
check "scaler.pkl exists" \
    "docker-compose exec -T fraud-detector test -f /models/scaler.pkl"
check "metrics.json exists" \
    "docker-compose exec -T fraud-detector test -f /models/metrics.json"

echo ""
echo "[Simulated Data]"
check "Simulated daily files exist" \
    "docker-compose exec -T simulator ls /data/simulated/*.pkl 2>/dev/null | grep -q pkl"

echo ""
echo "[Airflow DAGs]"
check "fraud_detection_pipeline DAG loaded" \
    "docker-compose exec -T airflow-web airflow dags list 2>/dev/null | grep -q fraud_detection_pipeline"
check "model_retraining DAG loaded" \
    "docker-compose exec -T airflow-web airflow dags list 2>/dev/null | grep -q model_retraining"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo " Results: $PASS passed, $FAIL failed"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if [ "$FAIL" -gt 0 ]; then
    exit 1
fi
