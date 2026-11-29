from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACKING_DB = PROJECT_ROOT / "mlflow.db"
DEFAULT_EXPERIMENT = "ecopulse-waste-detection"


def get_tracking_uri() -> str:
    """Resolve MLflow tracking URI, prioritizing environment variables."""
    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI", f"sqlite:///{TRACKING_DB.as_posix()}"
    ).strip()
    # Treat a bare host:port value as an HTTP tracking endpoint.
    if tracking_uri and "://" not in tracking_uri:
        tracking_uri = f"http://{tracking_uri}"
    return tracking_uri


def setup_tracking(experiment_name: str = DEFAULT_EXPERIMENT) -> None:
    """Configure MLflow tracking URI and experiment."""
    import mlflow

    tracking_uri = get_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def log_prediction(
    result: dict[str, Any],
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    site_id: Optional[str] = None,
    experiment_name: str = DEFAULT_EXPERIMENT,
) -> Optional[str]:
    """Log a privacy-safe inference summary to the configured MLflow server.

    Returns:
        The MLflow run_id if successful, or None if logging failed or is disabled.
    """
    if os.environ.get("ECOPULSE_DISABLE_MLFLOW", "").lower() in ("1", "true", "yes"):
        return None

    environment = os.environ.get("ECOPULSE_ENVIRONMENT", "local").strip().lower()
    # The local Compose MLflow server is intentionally private to the machine.
    # Render production telemetry goes to Prometheus/Grafana and Evidently;
    # do not attempt to send inference records to a local-only MLflow endpoint.
    if environment == "production":
        return None

    try:
        import mlflow

        setup_tracking(experiment_name)

        predictions = result.get("predictions", [])
        class_counts: dict[str, int] = {}
        confidences: list[float] = []
        for prediction in predictions:
            class_name = str(prediction.get("class_name", "unknown"))[:64]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
            try:
                confidence = float(prediction.get("confidence", 0))
            except (TypeError, ValueError):
                continue
            if 0 <= confidence <= 1:
                confidences.append(confidence)

        checkpoint = str(result.get("checkpoint", "unknown"))
        checkpoint_name = checkpoint.replace("\\", "/").rsplit("/", 1)[-1][:128]
        model_name = str(result.get("model", "YOLO11n"))[:128]
        assessment = result.get("assessment") if isinstance(result.get("assessment"), dict) else {}
        severity = assessment.get("severity", {})
        severity_level = severity.get("level", "unknown") if isinstance(severity, dict) else "unknown"

        with mlflow.start_run(run_name="waste-inference") as run:
            mlflow.set_tag("event_type", "inference")
            mlflow.set_tag("project", "EcoPulse AI")
            mlflow.set_tag("model", model_name)
            mlflow.set_tag("environment", environment)
            mlflow.set_tag("severity", str(severity_level)[:32])
            mlflow.log_param("checkpoint_name", checkpoint_name)
            mlflow.log_metric("total_detections", int(result.get("total_detections", len(predictions))))
            mlflow.log_metric("waste_object_count", int(assessment.get("waste_object_count", 0)))
            if confidences:
                mlflow.log_metric("mean_confidence", sum(confidences) / len(confidences))

            for class_name, count in class_counts.items():
                mlflow.log_metric(f"detections_{class_name}", count)

            mlflow.log_dict(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "environment": environment,
                    "model": model_name,
                    "checkpoint_name": checkpoint_name,
                    "total_detections": int(result.get("total_detections", len(predictions))),
                    "waste_object_count": int(assessment.get("waste_object_count", 0)),
                    "severity": str(severity_level)[:32],
                    "class_counts": class_counts,
                    "mean_confidence": sum(confidences) / len(confidences) if confidences else None,
                },
                "prediction.json",
            )
            return run.info.run_id
    except Exception as exc:
        print(f"Warning: MLflow inference logging failed ({type(exc).__name__}).")
        return None
