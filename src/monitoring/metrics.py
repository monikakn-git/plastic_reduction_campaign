"""Expose the latest offline quality and drift reports to Prometheus."""
from __future__ import annotations

import json
import math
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
        if not isinstance(drift_payload, dict):
            drift_payload = None

        metadata = (drift_payload or {}).get("ecopulse_metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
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
        for window, key in (("reference", "reference_rows"), ("current", "current_rows")):
            try:
                count = float(metadata.get(key, 0))
            except (TypeError, ValueError):
                count = 0.0
            drift_observations.add_metric([window], count if math.isfinite(count) else 0.0)
        if status == "ok":
            generated_at = metadata.get("generated_at_utc")
            if generated_at:
                try:
                    drift_generated.add_metric([], datetime.fromisoformat(generated_at).timestamp())
                except (TypeError, ValueError, OverflowError):
                    # A malformed optional timestamp must not break /metrics.
                    pass
            for item in drift_payload.get("metrics", []):
                if not isinstance(item, dict):
                    continue
                name = item.get("metric_name", "")
                if not isinstance(name, str):
                    continue
                value = item.get("value")
                if "DriftedColumnsCount" in name and isinstance(value, dict):
                    try:
                        count = float(value.get("count", 0))
                        share = float(value.get("share", 0))
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(count) and math.isfinite(share):
                        drift.add_metric(["drifted_columns", "all"], count)
                        drift.add_metric(["drift_share", "all"], share)
                elif "column=" in name and isinstance(value, (int, float)):
                    feature = name.split("column=", 1)[1].split(",", 1)[0]
                    p_value = float(value)
                    if math.isfinite(p_value):
                        drift.add_metric(["p_value", feature], p_value)
        evaluation_path = self.reports_dir / "yolo11n_best_test_evaluation.json"
        if evaluation_path.is_file():
            try:
                payload = json.loads(evaluation_path.read_text(encoding="utf-8"))
                for name, value in payload.get("metrics", {}).items():
                    if isinstance(value, (int, float)) and math.isfinite(float(value)):
                        evaluation.add_metric([name, "yolo11n"], float(value))
            except (OSError, ValueError, TypeError, AttributeError, json.JSONDecodeError):
                pass
        yield drift
        yield drift_generated
        yield drift_status
        yield drift_observations
        yield evaluation
