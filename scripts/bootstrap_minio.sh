#!/usr/bin/env bash
set -euo pipefail
mc alias set local http://minio:9000 minioadmin minioadmin
mc mb -p local/churn-raw || true
mc mb -p local/churn-featured || true
mc mb -p local/churn-models || true
mc mb -p local/mlflow || true
