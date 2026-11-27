"""Generate Evidently drift reports from reference and production observation CSVs."""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURE_COLUMNS = ["image_width", "image_height", "total_detections", "mean_confidence", "mean_box_area_ratio"] + [
    f"detections_{i}" for i in range(10)
]


def generate_report(
    reference_path: Path,
    current_path: Path,
    output_html: Path,
    output_json: Path,
    report_kind: str = "production",
) -> dict:
    reference = pd.read_csv(reference_path)
    current = pd.read_csv(current_path)
    required = {"model", *FEATURE_COLUMNS}
    for name, frame in (("reference", reference), ("current", current)):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{name} observations are missing columns: {sorted(missing)}")
        if frame.empty:
            raise ValueError(f"{name} observation file has no rows")
    # Keep only stable, privacy-safe summary fields. Timestamps and identifiers
    # are excluded so the report measures output/input-feature distribution shift.
    reference = reference[["model", *FEATURE_COLUMNS]]
    current = current[["model", *FEATURE_COLUMNS]]
    snapshot = Report([DataDriftPreset()]).run(current_data=current, reference_data=reference)
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output_html))
    payload = json.loads(snapshot.json())
    payload["ecopulse_metadata"] = {
        "report_kind": report_kind,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_rows": len(reference),
        "current_rows": len(current),
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def create_drift_demo(reference_path: Path, output_path: Path, rows: int = 300, seed: int = 42) -> Path:
    """Create a reproducible shifted sample from the reference without touching production data."""
    if rows < 1:
        raise ValueError("Demo row count must be at least 1")
    reference = pd.read_csv(reference_path)
    required = {"model", *FEATURE_COLUMNS}
    missing = required.difference(reference.columns)
    if missing or reference.empty:
        raise ValueError(f"Reference observations invalid; missing={sorted(missing)}")
    demo = reference.sample(n=rows, replace=True, random_state=seed).reset_index(drop=True)
    rng = random.Random(seed)
    # Simulate a new low-resolution source with more crowded scenes and lower confidence.
    for column in ("image_width", "image_height"):
        demo[column] = (demo[column] * 0.55).round().clip(lower=32)
    demo["total_detections"] = demo["total_detections"].apply(lambda value: int(value) + rng.randint(3, 8))
    demo["mean_confidence"] = (demo["mean_confidence"] * 0.55).clip(0, 1)
    demo["mean_box_area_ratio"] = (demo["mean_box_area_ratio"] * 1.8).clip(0, 1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    demo.to_csv(output_path, index=False)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare production inference summaries with a reference window")
    parser.add_argument("--reference", type=Path, required=True, help="Baseline/reference observation CSV")
    parser.add_argument("--current", type=Path, help="Recent production observation CSV")
    parser.add_argument("--demo", action="store_true", help="Generate shifted synthetic observations from the reference")
    parser.add_argument("--demo-output", type=Path, default=PROJECT_ROOT / "reports" / "drift_demo_current.csv")
    parser.add_argument("--demo-rows", type=int, default=300)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports" / "production_drift.html")
    parser.add_argument("--json", type=Path, default=PROJECT_ROOT / "reports" / "production_drift.json")
    args = parser.parse_args()
    current = args.current
    if args.demo:
        current = create_drift_demo(args.reference, args.demo_output, args.demo_rows)
        print(f"Created synthetic drift sample: {current}")
    if current is None:
        parser.error("--current is required unless --demo is specified")
    generate_report(args.reference, current, args.output, args.json, "synthetic_demo" if args.demo else "production")
    print(f"Evidently drift report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
