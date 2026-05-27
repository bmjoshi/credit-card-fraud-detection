#!/usr/bin/env bash
# start.sh — Bootstrap and start the fraud detection system

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo " Credit Card Fraud Detection System — Startup"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# Step 1: Pull and build images
echo ""
echo "[1/6] Building Docker images..."
docker-compose build --parallel

# Step 2: Start infrastructure (Postgres, Kafka, Zookeeper)
echo ""
echo "[2/6] Starting infrastructure services..."
docker-compose up -d postgres zookeeper kafka

echo "  Waiting for PostgreSQL to be ready..."
until docker-compose exec -T postgres pg_isready -U fraud_user -d fraud_detection > /dev/null 2>&1; do
    sleep 2
done
echo "  PostgreSQL ready."

echo "  Waiting for Kafka to be ready..."
until docker-compose exec -T kafka kafka-broker-api-versions --bootstrap-server localhost:9092 > /dev/null 2>&1; do
    sleep 3
done
echo "  Kafka ready."

# Step 3: Start Spark
echo ""
echo "[3/6] Starting Spark cluster..."
docker-compose up -d spark-master spark-worker

echo "  Waiting for Spark master..."
until curl -sf http://localhost:8080 > /dev/null 2>&1; do
    sleep 3
done
echo "  Spark master ready."

# Step 4: Generate initial dataset
echo ""
echo "[4/6] Generating simulated transaction dataset (this takes ~3-5 minutes)..."
docker-compose run --rm --no-deps simulator python simulator.py
echo "  Dataset generation complete."

# Step 5: Train initial model
echo ""
echo "[5/6] Training initial fraud detection model..."
docker-compose run --rm --no-deps fraud-detector python /opt/spark/src/model_trainer.py
echo "  Model training complete."

# Step 6: Start all remaining services
echo ""
echo "[6/6] Starting all services..."
docker-compose up -d

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo " All services are running!"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo " Grafana Dashboard : http://localhost:3000"
echo "   Login           : admin / fraud_grafana_2024"
echo ""
echo " Airflow UI        : http://localhost:8081"
echo "   Login           : admin / admin"
echo ""
echo " Spark Master UI   : http://localhost:8080"
echo ""
echo " Jupyter Notebook  : http://localhost:8888"
echo "   Token           : fraud_detection_notebook"
echo ""
echo " Kafka (external)  : localhost:29092"
echo " PostgreSQL        : localhost:5432 (fraud_user / fraud_pass)"
echo ""
echo " Run 'docker-compose logs -f fraud-detector' to watch fraud scoring."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
