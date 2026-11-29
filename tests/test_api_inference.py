import csv
import io

from fastapi.testclient import TestClient
from PIL import Image

from src.api import app as api_module
from src.monitoring import observations


def _png_bytes():
    image = Image.new("RGB", (12, 8), color="white")
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def test_predict_persists_real_inference_summary(monkeypatch, tmp_path):
    # This endpoint test should not inherit local Prometheus basic auth settings.
    monkeypatch.setenv("PROMETHEUS_METRICS_USERNAME", "")
    monkeypatch.setenv("PROMETHEUS_METRICS_PASSWORD", "")
    checkpoint = tmp_path / "yolo11n_best.pt"
    checkpoint.write_bytes(b"test checkpoint placeholder")
    output = tmp_path / "observations.csv"
    monkeypatch.setenv("ECOPULSE_DISABLE_STARTUP_DRIFT_REFRESH", "1")
    monkeypatch.setenv("ECOPULSE_DISABLE_MLFLOW", "1")
    monkeypatch.setattr(api_module, "DEFAULT_CHECKPOINTS", {"yolo11n": checkpoint})
    monkeypatch.setattr(api_module, "get_checkpoint_path", lambda model_name="yolo11n": checkpoint)
    monkeypatch.setattr(api_module, "_registered_model_for_serving", lambda model_name: None)
    monkeypatch.setattr(api_module, "_schedule_drift_refresh", lambda: False)
    monkeypatch.setattr(observations, "OBSERVATION_PATH", output)
    monkeypatch.setattr(api_module, "predict_image", lambda *args, **kwargs: {
        "image": "sample.png", "model": "YOLO11n", "checkpoint": str(checkpoint),
        "total_detections": 1,
        "predictions": [{"class_id": 5, "class_name": "bottle", "confidence": 0.91,
                         "bbox": [1, 1, 5, 6]}],
    })
    monkeypatch.setattr(api_module, "assess_detections", lambda *args, **kwargs: {
        "waste_object_count": 1, "severity": {"alert": False, "level": "low"},
    })
    monkeypatch.setattr(api_module, "enrich_assessment", lambda value: {
        **value, "ai_enrichment": {"provider": "rules"},
    })
    monkeypatch.setattr(api_module, "log_prediction", lambda *args, **kwargs: None)

    with TestClient(api_module.app) as client:
        response = client.post(
            "/predict",
            files={"file": ("sample.png", _png_bytes(), "image/png")},
        )
        metrics = client.get("/metrics")

    assert response.status_code == 200
    assert response.json()["total_detections"] == 1
    assert metrics.status_code == 200
    assert "http_requests_total" in metrics.text
    assert 'handler="/predict"' in metrics.text
    with output.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["model"] == "yolo11n"
    assert rows[0]["image_width"] == "12"
    assert rows[0]["detections_5"] == "1"


def test_predict_rejects_unsupported_mime_type(monkeypatch):
    monkeypatch.setenv("ECOPULSE_DISABLE_STARTUP_DRIFT_REFRESH", "1")
    with TestClient(api_module.app) as client:
        response = client.post(
            "/predict",
            files={"file": ("sample.png", _png_bytes(), "application/pdf")},
        )
    assert response.status_code == 415


def test_predict_rejects_corrupt_image(monkeypatch, tmp_path):
    checkpoint = tmp_path / "yolo11n_best.pt"
    checkpoint.write_bytes(b"test checkpoint placeholder")
    monkeypatch.setenv("ECOPULSE_DISABLE_STARTUP_DRIFT_REFRESH", "1")
    monkeypatch.setenv("ECOPULSE_DISABLE_MLFLOW", "1")
    monkeypatch.setattr(api_module, "DEFAULT_CHECKPOINTS", {"yolo11n": checkpoint})
    monkeypatch.setattr(api_module, "get_checkpoint_path", lambda model_name="yolo11n": checkpoint)
    monkeypatch.setattr(api_module, "_registered_model_for_serving", lambda model_name: None)
    with TestClient(api_module.app) as client:
        response = client.post(
            "/predict",
            files={"file": ("sample.png", b"not an image", "image/png")},
        )
    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is not a valid image."
