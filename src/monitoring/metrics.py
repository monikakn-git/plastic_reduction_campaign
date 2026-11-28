"""Expose the latest offline quality and drift reports to Prometheus."""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

from prometheus_client.core import GaugeMetricFamily


class MLOpsReportCollector:
    """Read report artifacts at scrape time so Grafana reflects the latest run."""

    def __init__(self, reports_dir: Path | None = None):
        self.reports_dir = reports_dir or Path(os.environ.get(
            "ECOPULSE_REPORTS_DIR", Path(__file__).resolve().parents[2] / "reports"
        ))

    def collect(self):
        drift = GaugeMetricFamily(
            "ecopulse_drift_value", "Latest Evidently drift report values",
            labels=["metric", "feature"],
        )
        drift_generated = GaugeMetricFamily(
            "ecopulse_drift_report_generated_timestamp_seconds",
            "Unix time when the latest drift report was generated",
        )
        drift_status = GaugeMetricFamily(
            "ecopulse_drift_status",
            "Whether a real-data Evidently drift comparison has enough samples",
            labels=["status"],
        )
        drift_observations = GaugeMetricFamily(
            "ecopulse_drift_observations",
            "Observation counts used by the latest Evidently drift report",
            labels=["window"],
        )
        evaluation = GaugeMetricFamily(
            "ecopulse_model_quality", "Latest offline model evaluation metrics",
            labels=["metric", "model"],
        )
        drift_path = self.reports_dir / "production_drift.json"
        drift_payload = None
        if drift_path.is_file():
            try:
                drift_payload = json.loads(drift_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                drift_payload = None

        metadata = (drift_payload or {}).get("ecopulse_metadata", {})
        valid_production_report = (
            metadata.get("report_kind") == "production"
            and (drift_payload or {}).get("status") in {"ok", "insufficient_data"}
        )
        # Ignore old reports without an explicit real-production status and
        # never export their sample counts as if they came from API traffic.
        if not valid_production_report:
            metadata = {}
        status = (drift_payload or {}).get("status") if valid_production_report else "insufficient_data"
        drift_status.add_metric([status], 1)
        drift_observations.add_metric(["reference"], float(metadata.get("reference_rows", 0)))
        drift_observations.add_metric(["current"], float(metadata.get("current_rows", 0)))
        if status == "ok":
            generated_at = metadata.get("generated_at_utc")
            if generated_at:
                drift_generated.add_metric([], datetime.fromisoformat(generated_at).timestamp())
            for item in drift_payload.get("metrics", []):
                name = item.get("metric_name", "")
                value = item.get("value")
                if "DriftedColumnsCount" in name and isinstance(value, dict):
                    drift.add_metric(["drifted_columns", "all"], float(value.get("count", 0)))
                    drift.add_metric(["drift_share", "all"], float(value.get("share", 0)))
                elif "column=" in name and isinstance(value, (int, float)):
                    feature = name.split("column=", 1)[1].split(",", 1)[0]
                    drift.add_metric(["p_value", feature], float(value))
        evaluation_path = self.reports_dir / "yolo11n_best_test_evaluation.json"
        if evaluation_path.is_file():
            try:
                payload = json.loads(evaluation_path.read_text(encoding="utf-8"))
                for name, value in payload.get("metrics", {}).items():
                    if isinstance(value, (int, float)):
                        evaluation.add_metric([name, "yolo11n"], float(value))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass
        yield drift
        yield drift_generated
        yield drift_status
        yield drift_observations
        yield evaluation
