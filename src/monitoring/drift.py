"""Generate Evidently drift reports from real API inference summaries."""
from __future__ import annotations

import argparse
import html
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = Path(os.environ.get("ECOPULSE_REPORTS_DIR", PROJECT_ROOT / "reports"))
REFERENCE_PATH = Path(os.environ.get("ECOPULSE_DRIFT_REFERENCE_PATH", REPORTS_DIR / "baseline_inference.csv"))
CURRENT_PATH = Path(os.environ.get(
    "ECOPULSE_OBSERVATIONS_PATH", PROJECT_ROOT / "monitoring" / "inference_observations.csv"
))
FEATURE_COLUMNS = [
    "image_width", "image_height", "total_detections", "mean_confidence",
    "mean_box_area_ratio",
] + [f"detections_{i}" for i in range(10)]
DEFAULT_MIN_SAMPLES = max(1, int(os.environ.get("ECOPULSE_DRIFT_MIN_OBSERVATIONS", "30")))


def _read_observations(path: Path) -> pd.DataFrame:
    """Read an observation CSV; a missing file means a real-data cold start."""
    if not path.is_file():
        return pd.DataFrame(columns=["model", *FEATURE_COLUMNS])
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=["model", *FEATURE_COLUMNS])
    required = {"model", *FEATURE_COLUMNS}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing observation columns: {sorted(missing)}")
    return frame


def _write_insufficient_report(
    *, reference_rows: int, current_rows: int, reference_total: int,
    current_total: int, min_samples: int, model: str | None, reason: str,
    output_html: Path, output_json: Path, environment: str = "local",
) -> dict:
    generated_at = datetime.now(timezone.utc).isoformat()
    payload = {
        "status": "insufficient_data",
        "metrics": [],
        "tests": [],
        "ecopulse_metadata": {
            "report_kind": "production",
            "generated_at_utc": generated_at,
            "model": model,
            "environment": environment,
            "reference_rows": reference_rows,
            "current_rows": current_rows,
            "reference_total_rows": reference_total,
            "current_total_rows": current_total,
            "min_samples": min_samples,
            "reason": reason,
        },
    }
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    title = "Production drift: insufficient real observations"
    body = (
        f"<h1>{title}</h1><p>{html.escape(reason)}</p>"
        f"<p>Model: {html.escape(model or 'undetermined')}<br>"
        f"Reference samples: {reference_rows} (total {reference_total})<br>"
        f"Current samples: {current_rows} (total {current_total})<br>"
        f"Minimum required per window: {min_samples}</p>"
    )
    output_html.write_text(
        "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\">"
        f"<title>{title}</title><body>{body}</body></html>",
        encoding="utf-8",
    )
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def generate_report(
    reference_path: Path = REFERENCE_PATH,
    current_path: Path = CURRENT_PATH,
    output_html: Path = REPORTS_DIR / "production_drift.html",
    output_json: Path = REPORTS_DIR / "production_drift.json",
    min_samples: int = DEFAULT_MIN_SAMPLES,
    model_name: str | None = None,
    environment: str | None = None,
) -> dict:
    """Compare same-model reference/current rows; never synthesize observations."""
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1")
    selected_environment = (
        environment
        or os.environ.get(
            "ECOPULSE_DRIFT_ENVIRONMENT",
            os.environ.get("ECOPULSE_ENVIRONMENT", "local"),
        )
    ).strip().lower()
    reference_all = _read_observations(reference_path)
    if os.environ.get("DATABASE_URL", "").strip():
        from src.monitoring.observations import read_postgres_observations

        current_rows = read_postgres_observations(selected_environment)
        current_all = pd.DataFrame(current_rows, columns=["model", *FEATURE_COLUMNS])
    else:
        current_all = _read_observations(current_path)
    reference_total = len(reference_all)
    current_total = len(current_all)

    reference_models = sorted(reference_all["model"].dropna().astype(str).unique().tolist())
    current_models = set(current_all["model"].dropna().astype(str).unique().tolist())
    if model_name:
        selected_model = model_name
    elif len(reference_models) == 1:
        selected_model = reference_models[0]
    elif len(reference_models) > 1:
        matching = sorted(set(reference_models) & current_models)
        selected_model = matching[0] if len(matching) == 1 else None
    else:
        selected_model = None

    if selected_model is None:
        reason = (
            "No reference model is available. Create a real baseline first."
            if not reference_models
            else "Multiple model slices match; specify --model to compare one model."
        )
        return _write_insufficient_report(
            reference_rows=0, current_rows=0, reference_total=reference_total,
            current_total=current_total, min_samples=min_samples, model=None,
            reason=reason, output_html=output_html, output_json=output_json,
            environment=selected_environment,
        )

    reference = reference_all.loc[
        reference_all["model"].astype(str) == selected_model, FEATURE_COLUMNS
    ]
    current = current_all.loc[
        current_all["model"].astype(str) == selected_model, FEATURE_COLUMNS
    ]
    if len(reference) < min_samples or len(current) < min_samples:
        reason = (
            f"Need at least {min_samples} real observations in each window for model "
            f"'{selected_model}'; found {len(reference)} reference and {len(current)} current."
        )
        return _write_insufficient_report(
            reference_rows=len(reference), current_rows=len(current),
            reference_total=reference_total, current_total=current_total,
            min_samples=min_samples, model=selected_model, reason=reason,
            output_html=output_html, output_json=output_json,
            environment=selected_environment,
        )

    # `model` is cohort metadata, not a drift feature. The report receives only
    # real privacy-safe image/detection summaries from the matching model slice.
    snapshot = Report([DataDriftPreset()]).run(
        current_data=current, reference_data=reference
    )
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output_html))
    payload = json.loads(snapshot.json())
    payload["status"] = "ok"
    payload["ecopulse_metadata"] = {
        "report_kind": "production",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": selected_model,
        "environment": selected_environment,
        "reference_rows": len(reference),
        "current_rows": len(current),
        "reference_total_rows": reference_total,
        "current_total_rows": current_total,
        "min_samples": min_samples,
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def refresh_production_report() -> dict:
    """Refresh the shared report using the persisted baseline and API observations."""
    return generate_report()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare real API inference summaries with a reference baseline"
    )
    parser.add_argument("--reference", type=Path, default=REFERENCE_PATH)
    parser.add_argument("--current", type=Path, default=CURRENT_PATH)
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "production_drift.html")
    parser.add_argument("--json", type=Path, default=REPORTS_DIR / "production_drift.json")
    parser.add_argument("--min-samples", type=int, default=DEFAULT_MIN_SAMPLES)
    parser.add_argument("--model", help="Model slice to compare; inferred when unambiguous")
    args = parser.parse_args()
    payload = generate_report(
        args.reference, args.current, args.output, args.json,
        args.min_samples, args.model,
    )
    metadata = payload["ecopulse_metadata"]
    print(
        f"Production drift status: {payload['status']} "
        f"(model={metadata.get('model')}, reference={metadata['reference_rows']}, "
        f"current={metadata['current_rows']}, minimum={metadata['min_samples']})"
    )
    print(f"Evidently report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
