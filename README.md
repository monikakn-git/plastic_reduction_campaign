# EcoPulse AI – Plastic Waste Detection & Reduction using Computer Vision and MLOps

EcoPulse AI is an end-to-end MLOps computer vision system designed to detect, categorize, and quantify plastic waste from imagery to prioritize cleanup campaigns and monitor waste reduction.

---

## 1. Project Architecture

```
EcoPulse AI /
├── artifacts/
│   ├── checkpoints/                 # Trained model weights (preserved)
│   │   ├── yolo11n_best.pt          # YOLO11n fine-tuned checkpoint (5.25 MB)
│   │   └── yolov8n_best.pt          # YOLOv8n baseline checkpoint (6.20 MB)
│   ├── datasets/
│   │   └── processed/               # DVC-tracked 10-class YOLO dataset
│   │       ├── data.yaml            # Dataset split config & 10-class mapping
│   │       ├── images/{train,val,test}  # 13,064 processed images
│   │       └── labels/{train,val,test}  # 13,064 matching YOLO annotations
│   └── features/                    # Feature engineering tabular artifacts
│       └── engineered_features.csv  # 13,064 image & object feature rows
├── configs/
│   ├── data.yaml                    # Dataset paths and canonical classes
│   └── train.yaml                   # Model training and smoke-test config
├── pipelines/
│   └── training_pipeline.py         # MLOps pipeline validator & trainer
├── reports/
│   ├── figures/                     # EDA and class distribution plots
│   ├── mlflow_artifacts/            # Exported MLflow run artifacts
│   ├── yolo11n_best_test_evaluation.json/.md
│   └── yolov8n_best_test_evaluation.json/.md
├── src/
│   ├── api/app.py                   # FastAPI prediction service
│   ├── campaigns/                   # Spatial hotspot detection & campaign planning
│   ├── data/
│   │   └── validate_yolo_dataset.py # Automated YOLO dataset validator
│   ├── features/                    # Feature engineering pipeline
│   ├── models/
│   │   ├── evaluate.py              # Model evaluation & latency benchmark
│   │   ├── predict.py               # Single-image detection entrypoint
│   │   └── train.py                 # Training script with MLflow logging
│   ├── tracking/mlflow_utils.py     # Central MLflow tracking utility
│   └── visualization/               # Dataset & evaluation plotting
├── tests/                           # Automated test suite (unittest)
│   ├── test_api.py
│   ├── test_dataset.py
│   ├── test_models.py
│   └── test_tracking.py
├── Dockerfile                       # Production container specification
├── .dockerignore                    # Docker build context exclusions
├── dvc.yaml                         # Reproducible DVC pipeline definition
├── mlflow.db                        # SQLite MLflow experiment database
└── requirements.txt                 # Project Python dependencies
```

---

## 2. Dataset Overview

- **Version 1:** `artifacts/datasets/processed/` (retained unchanged in DVC)
- **Total Images:** 13,064
  - **Train:** 9,798 images (9,798 labels)
  - **Val:** 1,960 images (1,960 labels)
  - **Test:** 1,306 images (1,306 labels)
- **Bounding Boxes:** 79,101 valid annotations
- **Number of Classes:** 10 canonical classes:
  - `0: litter`
  - `1: pile`
  - `2: face_mask`
  - `3: trash_bin`
  - `4: plastic_bag`
  - `5: bottle`
  - `6: cup`
  - `7: rope`
  - `8: sachet`
  - `9: straw`

### YOLO26s version 1 candidate

YOLO26s is configured as an experimental candidate on the original 10-class version 1 dataset. It writes to its own run directory and does not overwrite the existing YOLO11n or YOLOv8n checkpoints. Train it with `python -m src.models.train --config configs/train_yolo26s_v1.yaml`. After the candidate checkpoint is created at `runs/detect/ecopulse_v1_yolo26s/weights/best.pt`, the local UI exposes it as an experimental model option. Keep YOLO11n as the default and production baseline until the candidate is evaluated on the version 1 held-out test split.

---

## 3. Quick Start & Execution Commands

### A. Environment Setup
```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### B. Validate Dataset
```powershell
python src/data/validate_yolo_dataset.py
```

### C. Run Automated Tests
```powershell
python -m unittest discover tests
```

### D. Single-Image Waste Inference
Run inference with the default YOLO11n checkpoint:
```powershell
python src/models/predict.py --image "artifacts/datasets/processed/images/test/ATT104_20200301_164523.jpg" --confidence 0.25 --save
```
Run inference with YOLOv8n:
```powershell
python src/models/predict.py --image "artifacts/datasets/processed/images/test/ATT104_20200301_164523.jpg" --checkpoint "artifacts/checkpoints/yolov8n_best.pt" --confidence 0.25
```

### E. Model Evaluation (Without Retraining)
```powershell
# Evaluate YOLO11n on test split
python src/models/evaluate.py --checkpoint artifacts/checkpoints/yolo11n_best.pt --split test

# Evaluate YOLOv8n on test split
python src/models/evaluate.py --checkpoint artifacts/checkpoints/yolov8n_best.pt --split test
```

### F. Run MLOps Pipeline Dry-Run
```powershell
python pipelines/training_pipeline.py
```

### G. Launch MLflow UI
```powershell
python -m mlflow ui --backend-store-uri "sqlite:///D:/mlops/mlflow.db" --host 127.0.0.1 --port 5000
```
Open `http://127.0.0.1:5000` in your browser. The main experiment is `ecopulse-waste-detection`.

### H. Launch FastAPI Service
```powershell
uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --reload
```
Interactive API docs are available at `http://127.0.0.1:8000/docs`.
Open `http://127.0.0.1:8000/ui` for the EcoPulse Detection Studio. It lists checkpoints available to the API, including the locally trained YOLO26s candidate when present. Upload an image to see annotated detections, severity, impact notes, and recommendations. Privacy-safe numeric inference summaries are written to the configured Neon PostgreSQL database and the local CSV mirror; uploaded images are not sent to Neon. The UI links to the local Grafana dashboard and the detailed Evidently report.
If the MLflow registry is unreachable, the API falls back to local checkpoints in `artifacts/checkpoints/` so image inference can continue.

### Decision support and campaign planning

Each prediction also reports waste-object counts (excluding detected bins), a configurable low/medium/high/critical severity, a high/critical alert, potential environmental and sanitation concerns, practical recommendations, and a draft community campaign with success indicators. Default and pile-specific thresholds live in `configs/decision_support.yaml`; the API accepts `medium_threshold`, `high_threshold`, and `critical_threshold` overrides. The app compares follow-up counts on the same browser and asks a person to review campaign actions. Counts are not waste weight or volume, and listed health/environmental effects are possibilities to verify in the field.

When `OPENROUTER_API_KEY` is configured, EcoPulse uses OpenRouter to phrase impact notes, recommendations, and the campaign plan. It sends detected category counts, the already calculated severity, and a site recurrence count; it does not send the image, filename, site ID, or coordinates. Severity and alerts remain determined by local rules. If the key is absent or the AI request fails, the deterministic local guidance is used.

For local development, copy `.env.example` to `.env` and set `OPENROUTER_API_KEY` there. `.env` is ignored by Git and excluded from Docker build context; never commit or paste the key into source files. `OPENROUTER_MODEL` defaults to `openai/gpt-4o-mini`. For the existing Render service, add `OPENROUTER_API_KEY` as a secret under **Service → Environment** and set `OPENROUTER_MODEL` if desired. Render does not receive the local `.env` file. The free Render service runs the API only; local Docker Compose runs MLflow, Prometheus, and Grafana. Prometheus scrapes the Compose API, a host-run local API, and the public Render API; Grafana keeps these sources distinct by job.

---

## 4. Docker Deployment

Build the container:
```bash
docker build -t ecopulse-ai:latest .
```

Run the container:
```bash
docker run -d -p 8000:8000 --name ecopulse-api ecopulse-ai:latest
```
Check health:
```bash
curl http://localhost:8000/health
```

### Compose deployment (API + MLflow)

The API expects checkpoints in `artifacts/checkpoints/`. Start the API and tracking server with:

```bash
cp .env.example .env
# Set a unique GRAFANA_ADMIN_PASSWORD in .env before starting.
docker compose up --build -d
docker compose ps
```

The API is available at `http://localhost:8000/docs`, MLflow at `http://localhost:5001`,
Prometheus at `http://localhost:9090`, and Grafana at `http://localhost:3000` (default local login `admin` / `change-me-before-exposure`). Services bind to localhost so the metrics and MLflow UI are not exposed directly on a cloud host. Set a strong `GRAFANA_ADMIN_PASSWORD` in `.env` before using outside a local machine. Set `ECOPULSE_MAX_UPLOAD_BYTES` on the API service to change the default 10 MiB upload limit.

### Model evaluation, risk gate, and registry promotion

Evaluate the checkpoint on the test split, run the risk checks, then register/promote it only if both reports pass:

```bash
python src/models/evaluate.py --checkpoint artifacts/checkpoints/yolo11n_best.pt --split test --no-mlflow
python src/models/risk_quality_checks.py --checkpoint yolo11n
docker compose up -d mlflow
python src/models/registry.py --tracking-uri http://localhost:5001 --name yolo11n --checkpoint artifacts/checkpoints/yolo11n_best.pt --evaluation reports/yolo11n_best_test_evaluation.json --risk reports/model_risk_quality_report.json --promote
```

The registry command must use the HTTP tracking server because this project configures MLflow artifact proxying in Docker Compose. A local SQLite tracking URI cannot write to the server's `mlflow-artifacts:/` artifact URI. The registry records a PyFunc model wrapping the YOLO checkpoint, evaluation metrics, gate tags, and a checkpoint SHA-256 digest. The API resolves the MLflow `production` alias, downloads its checkpoint artifact, and verifies the digest before loading it. See the [MLflow alias workflow](https://mlflow.org/docs/latest/ml/model-registry/workflow) for registry concepts.

The registration run stores the serving model/checkpoint, evaluation JSON and Markdown, dataset configuration and summary, per-class metrics, evaluation visualizations, runtime requirements/environment, model risk report, Deepchecks JSON/HTML output when available, and a SHA-256 artifact manifest. Training runs retain the best/last checkpoints, results CSV, training arguments, dataset/config files, standard training plots, installed package snapshot, and a reproducibility manifest. Dataset contents stay in DVC; MLflow stores the dataset configuration and summary used for evaluation. For a model already registered, append the latest evidence to its current aliased run without creating another model version:

```bash
python src/models/registry.py --tracking-uri http://localhost:5001 --name yolo11n --checkpoint artifacts/checkpoints/yolo11n_best.pt --evaluation reports/yolo11n_best_test_evaluation.json --risk reports/model_risk_quality_report.json --backfill-existing
```

### Compare YOLO training histories with DVC Plots

The per-epoch training histories for YOLO11n, YOLOv8n, and the YOLO26s V1 candidate are visualized from existing MLflow/Ultralytics `results.csv` artifacts. Run the lightweight exporter to refresh the compact plot CSVs, then generate the interactive DVC HTML report:

```powershell
.\venv\Scripts\python.exe scripts\prepare_dvc_training_plots.py
.\venv\Scripts\dvc.exe plots show --out reports\dvc_plots\html
```

Open `reports/dvc_plots/html/index.html` or use **DVC: Show Plots** in the VS Code Command Palette / DVC Plots view. The eight plots overlay the three models for validation precision, recall, mAP50, mAP50–95, training box/classification loss, and validation box/classification loss. These are training/validation curves, not held-out test metrics. The original run args indicate the same dataset and validation split for all three histories; see `reports/dvc_plots/README.md` for source run IDs and provenance. The CSV snapshots are under 1 KB each and contain no images or checkpoints.

No DVC experiments exist in the current repository yet. The plot overlay compares the three existing model histories directly. Once these plot definitions and CSV snapshots are committed, `dvc plots diff <revision-a> <revision-b>` can compare them across Git revisions. The VS Code Experiments table only lists runs launched as DVC experiments; the current training histories are MLflow runs.

### Model quality, visual review, and production drift

Install the offline quality dependencies for Deepchecks and Evidently:

```bash
pip install -r requirements-quality.txt
```

Install FiftyOne and Supervision when you want an interactive visual review:

```bash
pip install -r requirements-vision-tools.txt
python src/visualization/inspect_with_fiftyone.py --checkpoint artifacts/checkpoints/yolo11n_best.pt --split test --limit 100
```

Pytest runs the automated checks with `python -m pytest`. The risk gate runs Deepchecks image/label integrity checks and writes JSON/HTML artifacts under `reports/`.

For production drift, generate a reference observation set from the held-out test images, then compare it with the privacy-safe inference summaries the API writes to `monitoring/inference_observations.csv`. The comparison filters both windows to the same model; if multiple reference model slices match current observations, select one with `--model`. `model` is cohort metadata, not an Evidently drift feature:

```bash
python src/monitoring/build_baseline.py --checkpoint artifacts/checkpoints/yolo11n_best.pt --limit 300
python src/monitoring/drift.py --reference reports/baseline_inference.csv --current monitoring/inference_observations.csv
```

The API exposes Prometheus request, inference-latency, class-detection, waste-object, severity-alert, AI-enrichment-provider, API-process CPU and resident-memory, and last-served model-version metrics at `/metrics`. Compose provisions a 20-panel Grafana dashboard that reads the latest Evidently drift report and test evaluation from the shared `reports/` mount. Prometheus scrapes the Compose API at `api:8000`, a host-run local API at `host.docker.internal:8000`, and Render at `https://plastic-reduction-campaign-2.onrender.com/metrics`; Grafana shows each source separately. The dashboard covers API health and errors, request and inference volume, latency, detection classes, waste counts and high/critical alerts, API-process CPU and memory, AI-provider versus rules-fallback usage, drift share and feature p-values, drift report age, offline model metrics, and serving registry version (`0` means local-checkpoint fallback). The drift collector also exposes `ecopulse_drift_status` and `ecopulse_drift_observations` so cold-start sample counts are visible at `/metrics`. New inference and AI-provider panels fill after the API receives requests; evaluation and drift panels require their corresponding report files. MLflow remains the place to inspect run lineage, full version evidence, and promotion history.

#### Phase 3: productionization, drift, and governance

Production drift uses only real summaries recorded by successful `/predict` requests. In Compose, these are appended to `monitoring/inference_observations.csv` on the host-mounted `monitoring/` directory. The API refreshes the report on startup and after every 25 newly logged predictions. Both the baseline and current window must have at least 30 rows for the same model; otherwise the report says `status: insufficient_data` and includes sample counts. No synthetic rows are created. The report mount is writable so Grafana's API metrics collector sees the updated report on its next scrape.

```bash
python src/monitoring/drift.py --reference reports/baseline_inference.csv --current monitoring/inference_observations.csv --min-samples 30
```

You can also run the command manually to refresh immediately. It defaults to the same baseline and real API observation paths. Use `--model yolo11n` if the reference contains multiple model slices and the intended comparison is not unambiguous:

```bash
python src/monitoring/drift.py --model yolo11n
```

The CSV stores aggregate image dimensions and detection statistics only; it does not store uploaded images or coordinates. Evidently therefore monitors shifts in these summaries, not visual/pixel-level image drift or model accuracy. A drift signal is an investigation trigger, not proof that accuracy fell: sample and label recent cases, evaluate them against the current production version, and promote a replacement only after the existing evaluation and risk gates pass. Rebuild the baseline after an approved model or data contract change. Docker Compose bind mounts preserve local observations and reports across container restarts. On Render, configure `DATABASE_URL` to persist observations through Neon restarts; the generated report file remains ephemeral and is regenerated from Neon at startup and after every 25 production observations. See [shared remote monitoring setup](docs/shared_remote_monitoring.md).

Model versions are immutable MLflow Registry records. Each registration captures the checkpoint digest, evaluation and risk evidence, dataset/config summary, and runtime manifest; its version number identifies that exact artifact and evidence bundle. The `production` alias is the mutable serving pointer, so rollback means moving the alias to a previously approved version. This preserves history and lets API health report the active version. Do not overwrite a registered checkpoint in place; register a new version and promote only after review.

Governance is implemented through reproducibility and release controls: DVC versions datasets, local MLflow tracks runs and immutable model versions, evaluation and risk-quality thresholds gate registration, SHA-256 verification protects checkpoints, and Jenkins runs quality checks before the Render API deploy hook. In the free Render setup, the hosted API serves the checkpoint URL and digest in `render.yaml`; it does not resolve the local MLflow `production` alias. After model review, update the checkpoint URL and SHA-256 in the Blueprint to release a new model. Keep credentials in environment/CI secret stores, retain only privacy-safe observation summaries, and record the reason, reviewer, evaluation evidence, and rollback target for each production promotion. These controls provide lineage, integrity, monitoring, and a human review point without treating unsupervised drift as automatic retraining or deployment.

The provisioned **EcoPulse MLOps Overview** Grafana dashboard shows local and Render request volume and errors, inference latency, detections by class, API health, CPU and memory, severity alerts, AI-provider usage, model version, offline test metrics, and Evidently drift. Grafana refreshes every 10 seconds and Prometheus scrapes local metrics every 10 seconds. Evidently reads privacy-safe observations from Neon when `DATABASE_URL` is configured, refreshes after each new prediction, and requires 30 same-model observations in both the reference and current windows before reporting a drift result. The API exposes the current summary at `/monitoring/status` and the detailed report at `/monitoring/drift`. Compose endpoints: Grafana `http://localhost:3000`, MLflow `http://localhost:5001`, Prometheus `http://localhost:9090`.

### Render deployment

The Render Blueprint manages the existing EcoPulse API/UI service on the free plan. Auto-deploy is off so Jenkins controls deployment after CI gates pass. The service downloads and verifies the configured YOLO11n checkpoint at startup. Render inference is monitored by Grafana and Evidently; Neon `DATABASE_URL` persists privacy-safe observations across restarts. Production inference events are not sent to local MLflow, and DagsHub is not required. Keep model-registry resolution disabled to preserve the deployed checkpoint. See [monitoring setup](docs/shared_remote_monitoring.md).

Before applying the Blueprint, push these files to the Git branch connected to Render. The API `WASTE_MODEL_URL` should point to a direct downloadable checkpoint URL and `WASTE_MODEL_SHA256` must match it. The current Hugging Face URL is verified at service startup. If you replace the checkpoint, update both values in `render.yaml`. The Render API does not connect to MLflow in this setup.

The detection UI is at the API service root URL. It fetches `/api` on load and shows only checkpoints actually present on the service. YOLO11n is the default Render model. Add and configure a YOLOv8n checkpoint separately before that option appears.

### Jenkins CI/CD

The root `Jenkinsfile` targets a Windows Jenkins agent. It runs lint/syntax checks, validates monitoring configuration, runs tests, retrieves the version 1 DVC dataset and a SHA-256-verified production checkpoint, validates and evaluates the baseline dataset/model, builds the API Docker image, and deploys only after gates pass. The YOLO26s version 1 candidate remains a separate experiment and does not replace production until it passes model evaluation and review. Render auto-deploy is disabled so Jenkins gates control production deployment. Local Compose MLflow stores local experiment and inference history; Grafana and Evidently monitor local and Render behavior. See [monitoring setup](docs/shared_remote_monitoring.md).

Configure the Windows Jenkins agent with Git, the Python 3.14 launcher (`py -3.14`), Docker Desktop in Linux-container mode, `curl.exe`, and the Jenkins Pipeline, Credentials Binding, JUnit, and PowerShell plugins. The Jenkinsfile keeps its Python virtual environment and pip/DVC caches under `D:\mlops\.cache\jenkins` and places the roughly 10 GB workspace under `D:\jenkins-workspace\<job-name>` so the dataset checkout stays off C:. Ensure the Jenkins service account can access D: and the DVC remote. The default DVC remote is `D:\mlops-dvc-storage`; set the Jenkins agent environment variable `ECOPULSE_DVC_REMOTE` if the remote lives elsewhere. Put provider credentials in Jenkins credentials/environment bindings, never in the repository. For GitHub branch indexing, configure a GitHub token/app credential in the Multibranch branch source rather than anonymous API access, which can be rate-limited. Create a Render API deploy hook and add it as a **Secret text** credential with ID `render-api-deploy-hook`. The public health URL is configured in the Jenkinsfile; only the deploy hook needs a Jenkins secret. The Jenkinsfile checks the release hook early, validates DVC/model inputs, runs tests and quality gates, builds and smoke-tests the Docker container, deploys only on `master`, then waits for Render health. No MLflow credentials or paid Render service are required. MLflow model promotion remains a local operation against the Compose tracking server; review candidate evidence before moving the alias.

---

## 5. Model Performance Summary (Test Split: 1,306 images)

| Metric | YOLO11n (`yolo11n_best.pt`) | YOLOv8n (`yolov8n_best.pt`) | Threshold / Gate |
|---|---|---|---|
| **File Size** | 5.25 MB | 6.20 MB | Edge deployable |
| **mAP50** | 0.2721 | 0.2761 | >= 0.20 (both PASS) |
| **mAP50-95** | 0.1652 | 0.1675 | Informational (YOLOv8n higher) |
| **Precision** | 0.3690 | 0.3626 | Informational |
| **Recall** | 0.3153 | 0.3296 | Informational (YOLOv8n higher) |
| **Mean Latency (CPU)** | 204.11 ms | 219.72 ms | <= 500 ms (PASS) |
| **Quality Gate** | **PASSED** | **PASSED** | Both exceed mAP50 and latency thresholds |

YOLO11n passed because its test report records mAP50 0.2721 (minimum 0.20) and mean CPU latency 204.11 ms (maximum 500 ms). The separate risk report also records passing precision, recall, p95 latency, model-size, robustness, and Deepchecks checks. This is a pass against configured thresholds; it does not establish that YOLO11n outperforms the YOLOv8n baseline. In these reports, YOLOv8n has slightly better mAP50 (0.2761), mAP50–95 (0.1675), and recall (0.3296). The robustness test covered only five images, so that result is a limited signal.

