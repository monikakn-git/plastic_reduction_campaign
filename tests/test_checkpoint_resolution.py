import pytest

from src.models import predict


def test_missing_requested_baseline_does_not_silently_select_other_model(monkeypatch, tmp_path):
    yolo11 = tmp_path / "yolo11n_best.pt"
    yolo11.touch()
    missing_v8 = tmp_path / "yolov8n_best.pt"
    monkeypatch.delenv("WASTE_MODEL_PATH", raising=False)
    monkeypatch.setattr(predict, "DEFAULT_CHECKPOINTS", {
        "yolo11n": yolo11,
        "yolov8n": missing_v8,
    })

    with pytest.raises(FileNotFoundError, match="requested model 'yolov8n'"):
        predict.get_checkpoint_path("yolov8n")


def test_missing_training_config_is_an_error(tmp_path):
    from src.models.train import train_model

    with pytest.raises(FileNotFoundError, match="Training config not found"):
        train_model(config_path=tmp_path / "missing.yaml")
