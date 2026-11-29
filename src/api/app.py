import base64
import io
import json
import os
import secrets
import tempfile
import threading
from contextlib import asynccontextmanager
from uuid import uuid4
from pathlib import Path
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.responses import PlainTextResponse
from PIL import Image, UnidentifiedImageError
import psutil
from starlette.concurrency import run_in_threadpool
from prometheus_client import Counter, Gauge, Histogram
from prometheus_client import REGISTRY
from prometheus_fastapi_instrumentator import Instrumentator, metrics

from src.campaigns.decision_support import (
    assess_detections,
    default_category_coverage_thresholds,
    default_category_thresholds,
    default_thresholds,
)
from src.campaigns.openrouter import enrich_assessment
from src.models.predict import (
    DEFAULT_CHECKPOINTS,
    get_checkpoint_path,
    load_model,
    predict_image,
    refresh_candidate_checkpoints,
)
from src.monitoring.observations import (
    count_postgres_observations,
    count_postgres_observations_by_model,
    log_observation,
)
from src.monitoring.metrics import MLOpsReportCollector
from src.tracking.mlflow_utils import log_prediction


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Start the asynchronous production-drift refresh with the API lifecycle."""
    _refresh_drift_report_on_startup()
    yield


app = FastAPI(
    title="EcoPulse AI Waste Detection API",
    description="Waste detection using YOLO11n and YOLOv8n baselines, with an optional local YOLO26s version 1 candidate",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def protect_metrics_endpoint(request, call_next):
    """Optionally require HTTP Basic auth for externally scraped metrics."""
    if request.url.path == "/metrics":
        username = os.environ.get("PROMETHEUS_METRICS_USERNAME", "")
        password = os.environ.get("PROMETHEUS_METRICS_PASSWORD", "")
        if username or password:
            authorization = request.headers.get("authorization", "")
            supplied_user = supplied_password = ""
            try:
                scheme, encoded = authorization.split(" ", 1)
                if scheme.lower() == "basic":
                    decoded = base64.b64decode(encoded, validate=True).decode("utf-8")
                    supplied_user, supplied_password = decoded.split(":", 1)
            except (ValueError, UnicodeDecodeError):
                pass
            user_ok = secrets.compare_digest(supplied_user, username)
            password_ok = secrets.compare_digest(supplied_password, password)
            if not (username and password and user_ok and password_ok):
                return PlainTextResponse(
                    "Metrics authentication required.",
                    status_code=401,
                    headers={"WWW-Authenticate": 'Basic realm="EcoPulse metrics"'},
                )
    return await call_next(request)


UI_FILE = Path(__file__).with_name("ui.html")
REPORTS_DIR = Path(os.environ.get("ECOPULSE_REPORTS_DIR", Path(__file__).resolve().parents[2] / "reports"))
MAX_UPLOAD_BYTES = int(os.environ.get("ECOPULSE_MAX_UPLOAD_BYTES", 10 * 1024 * 1024))
MAX_IMAGE_PIXELS = int(os.environ.get("ECOPULSE_MAX_IMAGE_PIXELS", 40_000_000))
INFERENCE_SECONDS = Histogram("ecopulse_inference_duration_seconds", "YOLO inference duration", ["model"])
DETECTIONS_TOTAL = Counter("ecopulse_detections_total", "Detections produced by class", ["model", "class_name"])
SERVED_MODEL_VERSION = Gauge(
    "ecopulse_served_model_version", "Model Registry version used by the latest inference (0 means local checkpoint)",
    ["model"],
)
WASTE_OBJECTS_TOTAL = Counter("ecopulse_waste_objects_total", "Waste objects detected, excluding bins", ["model"])
WASTE_ALERTS_TOTAL = Counter("ecopulse_waste_alerts_total", "Waste severity alerts generated", ["severity", "model"])
AI_ENRICHMENTS_TOTAL = Counter(
    "ecopulse_ai_enrichments_total", "Decision support enrichments by provider", ["provider"]
)
PROCESS_CPU_UTILIZATION = Gauge(
    "ecopulse_process_cpu_utilization_ratio",
    "API process CPU use as a fraction of total host CPU capacity",
)
PROCESS_MEMORY_BYTES = Gauge(
    "ecopulse_process_resident_memory_bytes", "API process resident memory in bytes"
)
_API_PROCESS = psutil.Process()
DRIFT_REFRESH_EVERY = int(os.environ.get("ECOPULSE_DRIFT_REFRESH_EVERY", "25"))
_DRIFT_REFRESH_LOCK = threading.Lock()
_DRIFT_OBSERVATIONS_SINCE_START = 0
_DRIFT_REFRESH_PENDING = False
_DRIFT_REFRESH_REQUESTED = False
PROCESS_CPU_UTILIZATION.set_function(
    lambda: _API_PROCESS.cpu_percent(interval=None) / 100 / max(psutil.cpu_count() or 1, 1)
)
PROCESS_MEMORY_BYTES.set_function(lambda: _API_PROCESS.memory_info().rss)
Instrumentator().add(metrics.default()).instrument(app).expose(app, include_in_schema=False)
REGISTRY.register(MLOpsReportCollector())


def _schedule_drift_refresh() -> bool:
    """Schedule a real-data report after each configured number of observations."""
    global _DRIFT_OBSERVATIONS_SINCE_START, _DRIFT_REFRESH_REQUESTED, _DRIFT_REFRESH_PENDING
    if DRIFT_REFRESH_EVERY < 1:
        return False
    with _DRIFT_REFRESH_LOCK:
        _DRIFT_OBSERVATIONS_SINCE_START += 1
        if _DRIFT_OBSERVATIONS_SINCE_START % DRIFT_REFRESH_EVERY:
            return False
        if _DRIFT_REFRESH_PENDING:
            _DRIFT_REFRESH_REQUESTED = True
            return False
        _DRIFT_REFRESH_PENDING = True
        return True


def _refresh_real_drift_report() -> None:
    """Run outside the prediction handler and publish only real-data reports."""
    global _DRIFT_REFRESH_PENDING, _DRIFT_REFRESH_REQUESTED
    while True:
        try:
            from src.monitoring.drift import refresh_production_report

            payload = refresh_production_report()
            metadata = payload.get("ecopulse_metadata", {})
            print(
                "Evidently production drift refresh: "
                f"status={payload.get('status')}, model={metadata.get('model')}, "
                f"current_rows={metadata.get('current_rows', 0)}"
            )
        except Exception as exc:
            # Monitoring failures must not affect image predictions.
            print(f"Warning: could not refresh Evidently drift report ({type(exc).__name__}).")

        with _DRIFT_REFRESH_LOCK:
            if _DRIFT_REFRESH_REQUESTED:
                _DRIFT_REFRESH_REQUESTED = False
                continue
            _DRIFT_REFRESH_PENDING = False
            return


def _persist_inference_observation(
    result: dict,
    model_name: str,
    image_width: int,
    image_height: int,
    registered: dict | None,
) -> None:
    """Write privacy-safe data after responding; telemetry errors are non-fatal."""
    try:
        persisted = log_observation(result, model_name, image_width, image_height, registered)
    except Exception as exc:
        print(f"Warning: observation persistence failed ({type(exc).__name__}).")
        return
    if persisted and _schedule_drift_refresh():
        _refresh_real_drift_report()


def _refresh_drift_report_on_startup() -> None:
    """Replace stale bundled reports with current persisted-data status on boot."""
    global _DRIFT_REFRESH_PENDING
    if os.environ.get("ECOPULSE_DISABLE_STARTUP_DRIFT_REFRESH", "").lower() in {"1", "true", "yes"}:
        return
    with _DRIFT_REFRESH_LOCK:
        if _DRIFT_REFRESH_PENDING:
            return
        _DRIFT_REFRESH_PENDING = True
    threading.Thread(
        target=_refresh_real_drift_report,
        name="ecopulse-drift-refresh",
        daemon=True,
    ).start()


def _registered_model_for_serving(model_name: str) -> dict | None:
    """Resolve registry aliases only when explicitly allowed."""
    registry_disabled = os.environ.get("ECOPULSE_DISABLE_MODEL_REGISTRY")
    if registry_disabled is None:
        registry_disabled = os.environ.get("ECOPULSE_DISABLE_MLFLOW", "")
    if registry_disabled.lower() in {"1", "true", "yes"}:
        return None

    from mlflow.exceptions import MlflowException
    from src.models.registry import resolve_model

    try:
        return resolve_model(model_name)
    except MlflowException as exc:
        # Keep local inference available if the configured registry cannot be reached.
        print(f"Warning: model registry unavailable; using local checkpoint: {exc}")
        return None


@app.get("/api")
def home():
    refresh_candidate_checkpoints()
    available_models = [
        model_name
        for model_name, checkpoint in DEFAULT_CHECKPOINTS.items()
        if checkpoint.is_file()
    ]
    configured_checkpoint = os.environ.get("WASTE_MODEL_PATH")
    if configured_checkpoint and Path(configured_checkpoint).is_file() and "yolo11n" not in available_models:
        available_models.insert(0, "yolo11n")
    return {
        "project": "EcoPulse AI",
        "message": "EcoPulse AI Waste Detection API is running",
        "available_models": available_models,
        "default_model": "yolo11n",
    }


@app.get("/monitoring/status")
def monitoring_status():
    """Return the latest persisted Evidently summary for the UI."""
    report_path = REPORTS_DIR / "production_drift.json"
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {"status": "starting", "model": None, "reference_rows": 0, "current_rows": 0, "min_samples": 30}

    metadata = payload.get("ecopulse_metadata", {})
    drift_share = None
    for metric in payload.get("metrics", []):
        if not isinstance(metric, dict):
            continue
        value = metric.get("value")
        if "DriftedColumnsCount" in str(metric.get("metric_name", "")) and isinstance(value, dict):
            drift_share = value.get("share")
            break

    # How many real predictions have been persisted to Neon for this environment.
    neon_rows = 0
    neon_rows_by_model: dict[str, int] = {}
    if os.environ.get("DATABASE_URL", "").strip():
        environment = os.environ.get("ECOPULSE_ENVIRONMENT", "local").strip().lower()
        if environment not in {"local", "production"}:
            environment = "local"
        try:
            neon_rows = count_postgres_observations(environment)
        except Exception as exc:
            # Monitoring must never block the status page.
            print(f"Warning: could not read Neon observation count ({type(exc).__name__}).")
        try:
            neon_rows_by_model = count_postgres_observations_by_model(environment)
        except Exception as exc:
            print(f"Warning: could not read Neon per-model counts ({type(exc).__name__}).")

    return {
        "status": payload.get("status", "unknown"),
        "model": metadata.get("model"),
        "environment": metadata.get("environment", "local"),
        "generated_at_utc": metadata.get("generated_at_utc"),
        "reference_rows": metadata.get("reference_rows", 0),
        "current_rows": metadata.get("current_rows", 0),
        "current_total_rows": metadata.get("current_total_rows", 0),
        "min_samples": metadata.get("min_samples", 30),
        "drift_share": drift_share,
        "observation_store": "Neon PostgreSQL" if os.environ.get("DATABASE_URL", "").strip() else "Local CSV",
        "neon_rows": neon_rows,
        "neon_rows_by_model": neon_rows_by_model,
    }


@app.get("/monitoring/drift", include_in_schema=False)
def monitoring_drift_report():
    """Open the latest detailed Evidently HTML report."""
    report_path = REPORTS_DIR / "production_drift.html"
    if not report_path.is_file():
        raise HTTPException(status_code=503, detail="The Evidently drift report is not ready yet.")
    return FileResponse(report_path, media_type="text/html")


@app.get("/decision-support/config")
def decision_support_config():
    return {
        "severity_thresholds": default_thresholds(),
        "category_thresholds": default_category_thresholds(),
        "category_coverage_thresholds_percent": default_category_coverage_thresholds(),
        "alert_levels": ["high", "critical"],
    }


@app.get("/", include_in_schema=False)
def landing_page():
    """Open the detection interface at the service's root URL."""
    return FileResponse(UI_FILE)


@app.get("/ui", include_in_schema=False)
def user_interface():
    """Serve the browser based image detection interface."""
    return FileResponse(UI_FILE)


@app.get("/health")
def health():
    try:
        refresh_candidate_checkpoints()
        active_checkpoint = get_checkpoint_path()
        registered = _registered_model_for_serving("yolo11n")
        if registered:
            active_checkpoint = Path(registered["path"])
        model = load_model(active_checkpoint)

        return {
            "status": "healthy",
            "model_loaded": True,
            "active_checkpoint": str(active_checkpoint),
            "classes": model.names,
            "available_checkpoints": {
                k: str(v) for k, v in DEFAULT_CHECKPOINTS.items() if v.is_file()
            },
            "production_model_version": registered["version"] if registered else None,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        )


@app.post("/predict")
async def predict(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    confidence: float = 0.25,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    site_id: Optional[str] = None,
    medium_threshold: Optional[int] = Query(default=None, ge=1, le=10000),
    high_threshold: Optional[int] = Query(default=None, ge=1, le=10000),
    critical_threshold: Optional[int] = Query(default=None, ge=1, le=10000),
    pile_medium_threshold: Optional[int] = Query(default=None, ge=1, le=10000),
    pile_high_threshold: Optional[int] = Query(default=None, ge=1, le=10000),
    pile_critical_threshold: Optional[int] = Query(default=None, ge=1, le=10000),
    pile_coverage_medium_percent: Optional[int] = Query(default=None, ge=1, le=100),
    pile_coverage_high_percent: Optional[int] = Query(default=None, ge=1, le=100),
    pile_coverage_critical_percent: Optional[int] = Query(default=None, ge=1, le=100),
    prior_site_inspections: int = Query(default=0, ge=0, le=10000),
    model_name: str = Query(
        default="yolo11n",
        description="Model key: yolo11n, yolov8n, or yolo26s_v1 when its candidate checkpoint is available",
    ),
):
    # Validate confidence
    if not 0.0 <= confidence <= 1.0:
        raise HTTPException(
            status_code=400,
            detail="Confidence must be between 0 and 1.",
        )

    threshold_values = [medium_threshold, high_threshold, critical_threshold]
    if any(value is not None for value in threshold_values):
        current = default_thresholds()
        selected = [
            medium_threshold if medium_threshold is not None else current["medium"],
            high_threshold if high_threshold is not None else current["high"],
            critical_threshold if critical_threshold is not None else current["critical"],
        ]
        if not (0 < selected[0] < selected[1] < selected[2]):
            raise HTTPException(status_code=400, detail="Severity thresholds must satisfy 0 < medium < high < critical.")

    # Validate image extension
    allowed_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
    }

    extension = Path(file.filename or "").suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=415,
            detail="Unsupported image format. Allowed: .jpg, .jpeg, .png, .bmp, .webp",
        )
    allowed_mime_types = {
        "image/jpeg", "image/png", "image/bmp", "image/webp", "application/octet-stream",
    }
    if file.content_type and file.content_type.lower() not in allowed_mime_types:
        raise HTTPException(status_code=415, detail="Unsupported image content type.")

    # Validate GPS coordinates
    if (latitude is None) != (longitude is None):
        raise HTTPException(
            status_code=400,
            detail="Provide both latitude and longitude, or neither.",
        )

    if latitude is not None:
        if not (
            -90 <= latitude <= 90
            and -180 <= longitude <= 180
        ):
            raise HTTPException(
                status_code=400,
                detail="Invalid GPS coordinates.",
            )

    refresh_candidate_checkpoints()
    if model_name not in DEFAULT_CHECKPOINTS:
        raise HTTPException(status_code=400, detail=f"Unknown model_name '{model_name}'.")

    try:
        # The experimental local checkpoint must be tested as trained; do not
        # silently substitute a registered version with the same model key.
        registered = (
            None
            if model_name == "yolo26s_v1"
            else _registered_model_for_serving(model_name)
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=503, detail=f"Model registry unavailable: {exc}") from exc
    checkpoint_path = Path(registered["path"]) if registered else get_checkpoint_path(model_name)
    SERVED_MODEL_VERSION.labels(model_name).set(int(registered["version"]) if registered else 0)
    if not checkpoint_path.is_file():
        raise HTTPException(
            status_code=400,
            detail=f"Requested model checkpoint '{model_name}' not found at {checkpoint_path}.",
        )

    temporary_path = None

    try:
        # Read uploaded image
        contents = await file.read(MAX_UPLOAD_BYTES + 1)

        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Image exceeds the {MAX_UPLOAD_BYTES}-byte upload limit.",
            )

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty.",
            )

        image_width = image_height = 0
        try:
            with Image.open(io.BytesIO(contents)) as image:
                image_width, image_height = image.size
                if image_width < 1 or image_height < 1 or image_width * image_height > MAX_IMAGE_PIXELS:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Image dimensions exceed the {MAX_IMAGE_PIXELS}-pixel processing limit.",
                    )
                image.verify()
        except HTTPException:
            raise
        except (UnidentifiedImageError, OSError, ImportError) as exc:
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc

        # Save temporary image
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension,
        ) as temporary_file:
            temporary_file.write(contents)
            temporary_path = temporary_file.name

        # Run inference
        with INFERENCE_SECONDS.labels(model_name).time():
            result = await run_in_threadpool(predict_image,
                temporary_path,
                confidence,
                checkpoint_path,
            )
        for prediction in result["predictions"]:
            DETECTIONS_TOTAL.labels(model_name, prediction["class_name"]).inc()
        try:
            pile_values = [pile_medium_threshold, pile_high_threshold, pile_critical_threshold]
            configured_pile = default_category_thresholds().get("pile", {})
            selected_pile = [
                pile_medium_threshold if pile_medium_threshold is not None else configured_pile.get("medium", 5),
                pile_high_threshold if pile_high_threshold is not None else configured_pile.get("high", 10),
                pile_critical_threshold if pile_critical_threshold is not None else configured_pile.get("critical", 20),
            ]
            if any(value is not None for value in pile_values) and not (
                0 < selected_pile[0] < selected_pile[1] < selected_pile[2]
            ):
                raise HTTPException(status_code=400, detail="Pile thresholds must satisfy 0 < medium < high < critical.")
            assessment = assess_detections(
                result["predictions"], medium_threshold, high_threshold, critical_threshold,
                {"pile": dict(zip(("medium", "high", "critical"), selected_pile))},
                prior_site_inspections,
                image_width,
                image_height,
                {"pile": {
                    "medium": pile_coverage_medium_percent if pile_coverage_medium_percent is not None else default_category_coverage_thresholds().get("pile", {}).get("medium", 10),
                    "high": pile_coverage_high_percent if pile_coverage_high_percent is not None else default_category_coverage_thresholds().get("pile", {}).get("high", 25),
                    "critical": pile_coverage_critical_percent if pile_coverage_critical_percent is not None else default_category_coverage_thresholds().get("pile", {}).get("critical", 45),
                }},
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        assessment = enrich_assessment(assessment)
        AI_ENRICHMENTS_TOTAL.labels(assessment.get("ai_enrichment", {}).get("provider", "unknown")).inc()
        WASTE_OBJECTS_TOTAL.labels(model_name).inc(assessment["waste_object_count"])
        if assessment["severity"]["alert"]:
            WASTE_ALERTS_TOTAL.labels(assessment["severity"]["level"], model_name).inc()
        result["run_id"] = uuid4().hex
        result["site_id"] = site_id
        result["latitude"] = latitude
        result["longitude"] = longitude
        result["assessment"] = assessment
        result["uploaded_filename"] = file.filename

        # Telemetry runs after the response. The loggers deliberately omit the
        # uploaded image, filename, coordinates, site ID, and bounding boxes.
        background_tasks.add_task(
            _persist_inference_observation,
            result,
            model_name,
            image_width,
            image_height,
            registered,
        )
        background_tasks.add_task(log_prediction, result)

        return result

    except HTTPException:
        raise

    except Exception as exc:
        print(f"Prediction request failed: {exc}")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed because of an internal server error.",
        )

    finally:
        # Remove temporary uploaded image
        if temporary_path and os.path.exists(temporary_path):
            try:
                os.remove(temporary_path)
            except OSError:
                pass
