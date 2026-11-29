import csv

from src.monitoring import observations


def test_summarize_outputs_stable_drift_features():
    result = {
        "predictions": [
            {"class_id": 5, "confidence": 0.8, "bbox": [10, 20, 30, 60]},
            {"class_id": 5, "confidence": 0.6, "bbox": [0, 0, 10, 10]},
        ]
    }
    summary = observations.summarize(result, "yolo11n", 100, 100, version=3)

    assert summary["total_detections"] == 2
    assert summary["detections_5"] == 2
    assert summary["mean_confidence"] == 0.7
    assert summary["model_version"] == 3


def test_log_observation_persists_only_summary(monkeypatch, tmp_path):
    output = tmp_path / "observations.csv"
    monkeypatch.setattr(observations, "OBSERVATION_PATH", output)
    observations.log_observation(
        {"predictions": []}, "yolo11n", 640, 480, {"version": 2}
    )

    with output.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["image_width"] == "640"
    assert "uploaded_filename" not in rows[0]


def test_log_observation_labels_environment_and_sends_only_features_to_postgres(
    monkeypatch, tmp_path
):
    output = tmp_path / "observations.csv"
    captured = {}
    monkeypatch.setattr(observations, "OBSERVATION_PATH", output)
    monkeypatch.setenv("DATABASE_URL", "postgresql://example.invalid/test")
    monkeypatch.setenv("ECOPULSE_ENVIRONMENT", "production")
    monkeypatch.setattr(
        observations,
        "_insert_postgres_observation",
        lambda uri, record, environment: captured.update(
            uri=uri, record=record, environment=environment
        ),
    )
    observations.log_observation(
        {
            "uploaded_filename": "private.jpg",
            "latitude": 1.2,
            "longitude": 3.4,
            "site_id": "private-site",
            "predictions": [
                {
                    "class_id": 5,
                    "class_name": "bottle",
                    "confidence": 0.8,
                    "bbox": [1, 2, 3, 4],
                }
            ],
        },
        "yolo11n",
        640,
        480,
        None,
    )

    assert captured["environment"] == "production"
    assert captured["record"]["detections_5"] == 1
    assert not {"uploaded_filename", "latitude", "longitude", "site_id", "bbox"} & set(
        captured["record"]
    )


def test_api_exposes_prometheus_scrape_endpoint():
    from src.api.app import app

    paths = {route.path for route in app.routes}
    assert "/metrics" in paths


def test_metrics_endpoint_can_require_basic_auth(monkeypatch):
    import base64

    from fastapi.testclient import TestClient
    from src.api.app import app

    monkeypatch.setenv("PROMETHEUS_METRICS_USERNAME", "scraper")
    monkeypatch.setenv("PROMETHEUS_METRICS_PASSWORD", "long-test-secret")
    client = TestClient(app)

    assert client.get("/metrics").status_code == 401
    auth = base64.b64encode(b"scraper:long-test-secret").decode("ascii")
    assert client.get("/metrics", headers={"Authorization": f"Basic {auth}"}).status_code == 200
