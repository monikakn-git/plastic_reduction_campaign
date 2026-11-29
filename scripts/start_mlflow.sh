#!/bin/sh
set -eu

: "${MLFLOW_TRACKING_USERNAME:=admin}"
: "${MLFLOW_TRACKING_PASSWORD:?Set MLFLOW_TRACKING_PASSWORD before starting MLflow}"
: "${MLFLOW_FLASK_SERVER_SECRET_KEY:?Set MLFLOW_FLASK_SERVER_SECRET_KEY before starting MLflow}"
: "${MLFLOW_BACKEND_STORE_URI:=sqlite:////var/data/mlflow.db}"
: "${MLFLOW_ARTIFACTS_DESTINATION:=/var/data/mlartifacts}"

export MLFLOW_AUTH_ADMIN_USERNAME="$MLFLOW_TRACKING_USERNAME"
export MLFLOW_AUTH_ADMIN_PASSWORD="$MLFLOW_TRACKING_PASSWORD"
mkdir -p "$MLFLOW_ARTIFACTS_DESTINATION"
chown mlflow:mlflow /var/data
for database_file in /var/data/mlflow.db /var/data/mlflow.db-shm /var/data/mlflow.db-wal; do
  if [ -e "$database_file" ]; then
    chown mlflow:mlflow "$database_file"
  fi
done
chown mlflow:mlflow "$MLFLOW_ARTIFACTS_DESTINATION"

# Accept the public Render host and Render's private service hostname for API-to-MLflow traffic.
allowed_hosts="${RENDER_EXTERNAL_HOSTNAME:-localhost},localhost:*,localhost:5001,127.0.0.1:*,mlflow:5000,ecopulse-mlflow:5000,plastic-reduction-mlflow-*:*"
exec gosu mlflow:mlflow mlflow server \
  --host 0.0.0.0 \
  --port "${PORT:-5000}" \
  --backend-store-uri "$MLFLOW_BACKEND_STORE_URI" \
  --serve-artifacts \
  --artifacts-destination "$MLFLOW_ARTIFACTS_DESTINATION" \
  --app-name basic-auth \
  --allowed-hosts "$allowed_hosts"
