# EcoPulse monitoring setup without hosted MLflow

EcoPulse keeps experiment tracking in the local Docker Compose MLflow service.
Local and Render operational metrics are monitored with Prometheus/Grafana;
Evidently computes drift from privacy-safe inference summaries. Neon PostgreSQL
is the durable store for production summaries so Render restarts do not erase
the observations used by Evidently. DagsHub is not required and production
inference events are not sent to MLflow.

## Local PowerShell

Start the local API, MLflow, Prometheus, and Grafana stack:

```powershell
docker compose up -d
docker compose ps
```

The Compose API sends local inference events to its MLflow service at
`http://mlflow:5000`. Open MLflow at `http://127.0.0.1:5001`, Grafana at
`http://127.0.0.1:3000`, Prometheus at `http://127.0.0.1:9090`, and the API at
`http://127.0.0.1:8000`. MLflow's Docker volume preserves its experiment history
across container restarts. The MLflow UI uses credentials from `.env` or the
local-only Compose defaults.

For a host-run FastAPI process, point it at the Docker MLflow service for local
inference events:

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5001"
.\venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Without that override, host-run tracking uses the project's local SQLite
`mlflow.db`.

## Render and Grafana Cloud

The existing Render service keeps auto-deploy disabled. Configure its existing
Environment page with:

```text
ECOPULSE_ENVIRONMENT=production
ECOPULSE_DISABLE_MLFLOW=true
ECOPULSE_DISABLE_MODEL_REGISTRY=true
DATABASE_URL=<Neon PostgreSQL TLS connection string>
PROMETHEUS_METRICS_USERNAME=<metrics scrape user>
PROMETHEUS_METRICS_PASSWORD=<long random metrics password>
```

Grafana Cloud should scrape
`https://plastic-reduction-campaign-2.onrender.com/metrics` using the metrics
Basic Auth credentials and job label `ecopulse-render`. Configure local
Prometheus remote-write separately if local metrics should also appear in
Grafana Cloud. Local Compose Grafana uses local Prometheus directly.

Neon stores aggregate observation fields (environment, model/version, time,
image dimensions, detection count, confidence and box-area summaries). It does
not store uploaded images, filenames, coordinates, site names, or detection
boxes. Local Compose observations and reports remain on bind-mounted folders.

## Verify

1. Send a real prediction to the local API and Render API. `/health` alone does
   not create an inference record.
2. Check `/metrics` for request, error, inference, and drift metrics. On Render,
   use Basic Auth for the protected metrics endpoint.
3. In local MLflow at `http://127.0.0.1:5001`, select
   `ecopulse-waste-detection` to see local `waste-inference` events. Existing
   experiment/model comparison history remains in its original local store; it
   is not moved or overwritten by this configuration.
4. Open the EcoPulse dashboard in Grafana. Filter by `environment` or `job` to
   distinguish local traffic from Render production traffic.
5. Evidently refreshes the drift report at startup and every 25 persisted
   production observations. It compares matching model slices with the
   reference baseline; until the configured minimum sample count is reached,
   the result is `insufficient_data`. The JSON/HTML report is generated under
   `reports/`; production observations persist in Neon.

## Required services and limits

- Local MLflow, Grafana, Prometheus, and Evidently's API-side report generation
  run with the local Compose stack. Render does not connect to local MLflow.
- Neon and Grafana Cloud are optional external services for durable production
  observations and hosted dashboards. Without Neon, Render's local filesystem
  is ephemeral and production drift history will not survive restarts.
- Configure credentials in local `.env` and the existing Render service
  settings. Never commit secrets or send images/location data to monitoring.
- Production observability changes take effect only after the existing
  Jenkins-controlled deployment process releases the code. This repository
  change does not trigger a deployment.
