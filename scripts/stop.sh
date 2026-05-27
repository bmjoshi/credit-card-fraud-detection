#!/usr/bin/env bash
# stop.sh — Gracefully stop the fraud detection system

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo "Stopping all services..."
docker-compose down

echo "Done. Data volumes are preserved."
echo "Run 'docker-compose down -v' to also remove all data volumes."
