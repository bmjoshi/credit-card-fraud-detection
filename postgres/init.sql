-- Fraud Detection System - PostgreSQL Schema

CREATE DATABASE fraud_detection;
\c fraud_detection;

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ─────────────────────────────────────────────
-- All scored transactions (written by Spark)
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS transactions_scored (
    id                  BIGSERIAL PRIMARY KEY,
    transaction_id      BIGINT NOT NULL,
    tx_datetime         TIMESTAMP NOT NULL,
    customer_id         INTEGER NOT NULL,
    terminal_id         INTEGER NOT NULL,
    tx_amount           DECIMAL(12,2) NOT NULL,
    tx_time_seconds     INTEGER,
    tx_time_days        INTEGER,
    tx_during_weekend   SMALLINT DEFAULT 0,
    tx_during_night     SMALLINT DEFAULT 0,
    tx_fraud            SMALLINT DEFAULT 0,       -- ground truth (from simulator)
    tx_fraud_scenario   SMALLINT DEFAULT 0,
    fraud_probability   DECIMAL(6,5),
    is_fraud_predicted  SMALLINT DEFAULT 0,
    detected_at         TIMESTAMP DEFAULT NOW(),
    created_at          TIMESTAMP DEFAULT NOW()
);

CREATE INDEX idx_ts_tx_datetime    ON transactions_scored (tx_datetime);
CREATE INDEX idx_ts_customer_id    ON transactions_scored (customer_id);
CREATE INDEX idx_ts_terminal_id    ON transactions_scored (terminal_id);
CREATE INDEX idx_ts_fraud_pred     ON transactions_scored (is_fraud_predicted);
CREATE INDEX idx_ts_detected_at    ON transactions_scored (detected_at);

-- ─────────────────────────────────────────────
-- Fraud alerts (high-confidence detections)
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS fraud_alerts (
    id                  BIGSERIAL PRIMARY KEY,
    transaction_id      BIGINT NOT NULL,
    tx_datetime         TIMESTAMP NOT NULL,
    customer_id         INTEGER NOT NULL,
    terminal_id         INTEGER NOT NULL,
    tx_amount           DECIMAL(12,2) NOT NULL,
    fraud_probability   DECIMAL(6,5),
    tx_fraud_scenario   SMALLINT DEFAULT 0,
    alert_status        VARCHAR(20) DEFAULT 'open',   -- open, confirmed, dismissed
    detected_at         TIMESTAMP DEFAULT NOW(),
    created_at          TIMESTAMP DEFAULT NOW()
);

CREATE INDEX idx_fa_tx_datetime ON fraud_alerts (tx_datetime);
CREATE INDEX idx_fa_customer_id ON fraud_alerts (customer_id);
CREATE INDEX idx_fa_alert_status ON fraud_alerts (alert_status);

-- ─────────────────────────────────────────────
-- Daily model performance metrics (written by Airflow)
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS model_metrics (
    id                      BIGSERIAL PRIMARY KEY,
    model_version           VARCHAR(50),
    training_window_days    INTEGER,
    n_train                 INTEGER,
    n_test                  INTEGER,
    fraud_rate              DECIMAL(8,6),
    auc_roc                 DECIMAL(6,4),
    avg_precision           DECIMAL(6,4),
    card_precision_100      DECIMAL(6,4),
    trained_at              TIMESTAMP DEFAULT NOW(),
    created_at              TIMESTAMP DEFAULT NOW()
);

-- ─────────────────────────────────────────────
-- Daily aggregate statistics (written by Airflow monitoring DAG)
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS daily_stats (
    id                      BIGSERIAL PRIMARY KEY,
    stat_date               DATE NOT NULL UNIQUE,
    total_transactions      INTEGER DEFAULT 0,
    total_frauds_detected   INTEGER DEFAULT 0,
    total_frauds_actual     INTEGER DEFAULT 0,
    fraud_rate_detected     DECIMAL(8,6),
    fraud_rate_actual       DECIMAL(8,6),
    avg_tx_amount           DECIMAL(12,2),
    avg_fraud_amount        DECIMAL(12,2),
    precision_score         DECIMAL(6,4),
    recall_score            DECIMAL(6,4),
    created_at              TIMESTAMP DEFAULT NOW()
);

CREATE INDEX idx_ds_stat_date ON daily_stats (stat_date);

-- ─────────────────────────────────────────────
-- Fraud pattern shift alerts (written by Airflow)
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS pattern_shift_alerts (
    id                  BIGSERIAL PRIMARY KEY,
    alert_date          DATE NOT NULL,
    metric_name         VARCHAR(50),
    baseline_value      DECIMAL(10,6),
    current_value       DECIMAL(10,6),
    deviation_pct       DECIMAL(8,2),
    severity            VARCHAR(20),    -- low, medium, high
    message             TEXT,
    acknowledged        BOOLEAN DEFAULT FALSE,
    created_at          TIMESTAMP DEFAULT NOW()
);

-- ─────────────────────────────────────────────
-- Grafana read-only user
-- ─────────────────────────────────────────────
CREATE USER grafana_reader WITH PASSWORD 'grafana_read_pass';
GRANT CONNECT ON DATABASE fraud_detection TO grafana_reader;
GRANT USAGE ON SCHEMA public TO grafana_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO grafana_reader;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO grafana_reader;

-- Airflow metadata DB (separate from fraud detection data)
CREATE DATABASE airflow;
CREATE USER airflow_user WITH PASSWORD 'airflow_pass';
GRANT ALL PRIVILEGES ON DATABASE airflow TO airflow_user;
