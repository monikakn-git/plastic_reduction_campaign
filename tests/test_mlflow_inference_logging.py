from types import SimpleNamespace

from src.tracking import mlflow_utils


class _Run:
    info = SimpleNamespace(run_id="test-run")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class _MLflowStub:
    def __init__(self):
        self.tags = {}
        self.params = {}
        self.metrics = {}
        self.artifacts = {}

    def set_tracking_uri(self, _uri):
        pass

    def set_experiment(self, _name):
        pass

    def start_run(self, **_kwargs):
        return _Run()

    def set_tag(self, name, value):
        self.tags[name] = value

    def log_param(self, name, value):
        self.params[name] = value

    def log_metric(self, name, value):
        self.metrics[name] = value

    def log_dict(self, value, path):
        self.artifacts[path] = value


def test_prediction_mlflow_event_is_environment_labeled_and_privacy_safe(
    monkeypatch,
):
    import sys

    stub = _MLflowStub()
    monkeypatch.setitem(sys.modules, "mlflow", stub)
    monkeypatch.setenv("ECOPULSE_DISABLE_MLFLOW", "false")
    monkeypatch.setenv("ECOPULSE_ENVIRONMENT", "local")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///:memory:")
    result = {
        "model": "YOLO11n",
        "checkpoint": r"D:\private\weights\best.pt",
        "total_detections": 1,
        "uploaded_filename": "personal-photo.jpg",
        "image_path": "/tmp/private-photo.jpg",
        "latitude": 12.3,
        "longitude": 45.6,
        "site_id": "private-location",
        "predictions": [
            {
                "class_id": 5,
                "class_name": "bottle",
                "confidence": 0.82,
                "bbox": [1, 2, 3, 4],
            }
        ],
        "assessment": {
            "waste_object_count": 1,
            "severity": {"level": "low"},
        },
    }

    run_id = mlflow_utils.log_prediction(
        result, latitude=12.3, longitude=45.6, site_id="private-location"
    )
    serialized = repr(stub.artifacts)

    assert run_id == "test-run"
    assert stub.tags["environment"] == "local"
    assert stub.metrics["detections_bottle"] == 1
    for sensitive_value in (
        "personal-photo.jpg",
        "/tmp/private-photo.jpg",
        "private-location",
        "12.3",
        "45.6",
        "bbox",
    ):
        assert sensitive_value not in serialized


def test_production_inference_is_not_sent_to_local_mlflow(monkeypatch):
    monkeypatch.setenv("ECOPULSE_DISABLE_MLFLOW", "false")
    monkeypatch.setenv("ECOPULSE_ENVIRONMENT", "production")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")

    assert mlflow_utils.log_prediction({"predictions": []}) is None
