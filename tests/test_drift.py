import json
from pathlib import Path

import pandas as pd

from src.monitoring import drift


def _frame(model, count):
    rows = []
    for index in range(count):
        row = {column: float(index + 1) for column in drift.FEATURE_COLUMNS}
        row.update(model=model, timestamp_utc=f"2026-01-01T00:00:{index:02d}+00:00")
        rows.append(row)
    return pd.DataFrame(rows)


def test_generate_report_compares_only_matching_model_slice(monkeypatch, tmp_path):
    # Keep machine-local .env database settings from redirecting this CSV test.
    monkeypatch.setenv("DATABASE_URL", "")
    reference = tmp_path / "reference.csv"
    current = tmp_path / "current.csv"
    _frame("yolo11n", 3).to_csv(reference, index=False)
    pd.concat([_frame("yolo11n", 3), _frame("yolov8n", 4)]).to_csv(current, index=False)
    output_html, output_json = tmp_path / "drift.html", tmp_path / "drift.json"
    captured = {}

    class Snapshot:
        def save_html(self, path):
            open(path, "w", encoding="utf-8").write("<html>real data test</html>")

        def json(self):
            return json.dumps({"metrics": [], "tests": []})

    class FakeReport:
        def __init__(self, presets):
            captured["presets"] = presets

        def run(self, *, current_data, reference_data):
            captured["current"] = current_data
            captured["reference"] = reference_data
            return Snapshot()

    monkeypatch.setattr(drift, "Report", FakeReport)
    payload = drift.generate_report(
        reference, current, output_html, output_json, min_samples=2
    )

    assert payload["status"] == "ok"
    assert payload["ecopulse_metadata"]["model"] == "yolo11n"
    assert len(captured["current"]) == 3
    assert "model" not in captured["current"].columns
    assert len(captured["reference"]) == 3
    assert output_html.is_file() and output_json.is_file()


def test_generate_report_reports_insufficient_data_without_fabricating_rows(
    monkeypatch, tmp_path
):
    # This test exercises the CSV cold-start path, independent of Neon settings.
    monkeypatch.setenv("DATABASE_URL", "")
    reference, current = tmp_path / "reference.csv", tmp_path / "current.csv"
    _frame("yolo11n", 2).to_csv(reference, index=False)
    _frame("yolo11n", 1).to_csv(current, index=False)
    output_html, output_json = tmp_path / "drift.html", tmp_path / "drift.json"

    payload = drift.generate_report(
        reference, current, output_html, output_json, min_samples=2
    )

    assert payload["status"] == "insufficient_data"
    assert payload["ecopulse_metadata"]["current_rows"] == 1
    assert output_json.is_file()
    assert not payload.get("synthetic_demo")


def test_drift_reports_cold_start(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", "")
    output_html, output_json = tmp_path / "drift.html", tmp_path / "drift.json"
    payload = drift.generate_report(
        tmp_path / "missing-reference.csv", tmp_path / "missing-current.csv",
        output_html, output_json, min_samples=2,
    )
    assert payload["status"] == "insufficient_data"
    assert payload["ecopulse_metadata"]["reference_total_rows"] == 0
    assert payload["ecopulse_metadata"]["current_total_rows"] == 0


def test_generate_report_reads_environment_slice_from_postgres(
    monkeypatch, tmp_path
):
    from src.monitoring import observations

    reference = tmp_path / "reference.csv"
    _frame("yolo11n", 3).to_csv(reference, index=False)
    captured = {}
    rows = _frame("yolo11n", 3).to_dict(orient="records")
    monkeypatch.setenv("DATABASE_URL", "postgresql://example.invalid/test")
    monkeypatch.setenv("ECOPULSE_DRIFT_ENVIRONMENT", "production")
    monkeypatch.setattr(
        observations,
        "read_postgres_observations",
        lambda environment, limit=5000: captured.update(environment=environment) or rows,
    )

    class Snapshot:
        def save_html(self, path):
            Path(path).write_text("<html/>", encoding="utf-8")

        def json(self):
            return json.dumps({"metrics": [], "tests": []})

    class FakeReport:
        def __init__(self, _presets):
            pass

        def run(self, *, current_data, reference_data):
            return Snapshot()

    monkeypatch.setattr(drift, "Report", FakeReport)
    result = drift.generate_report(
        reference, tmp_path / "ignored.csv", tmp_path / "drift.html",
        tmp_path / "drift.json", min_samples=2,
    )

    assert result["status"] == "ok"
    assert result["ecopulse_metadata"]["environment"] == "production"
    assert captured["environment"] == "production"
