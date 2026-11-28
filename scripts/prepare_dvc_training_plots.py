"""Export compact, normalized snapshots of verified YOLO training histories for DVC plots.

This only copies columns from existing CSV artifacts; it never trains or changes
checkpoints, MLflow runs, or model selection.
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "reports" / "dvc_plots" / "training_history"

SOURCES = {
    "yolo11n_plitterstreet.csv": ROOT / "mlruns/2/5dab3164f43d4bae9070e87daa2f24c7/artifacts/training_source/results.csv",
    "yolov8n_plitterstreet.csv": ROOT / "mlruns/2/6db5021db93b4b4c9904617afa425d1f/artifacts/training_source/results.csv",
    "yolo26s_v1.csv": ROOT / "mlruns/7/0ec5a2b606da4416a25304473e8c302d/artifacts/training/results.csv",
}

COLUMNS = {
    "epoch": "epoch",
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "map50": "metrics/mAP50(B)",
    "map50_95": "metrics/mAP50-95(B)",
    "train_box_loss": "train/box_loss",
    "train_cls_loss": "train/cls_loss",
    "val_box_loss": "val/box_loss",
    "val_cls_loss": "val/cls_loss",
}


def normalize(source: Path, destination: Path) -> int:
    if not source.is_file():
        raise FileNotFoundError(f"Expected existing training CSV is missing: {source}")
    with source.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(COLUMNS.values()).difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{source} is missing expected columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"No epoch rows found in {source}")
    epochs: set[int] = set()
    for row in rows:
        try:
            epoch = int(float(row[COLUMNS["epoch"]]))
            if epoch in epochs:
                raise ValueError(f"Duplicate epoch {epoch} in {source}")
            epochs.add(epoch)
            for output_name, source_name in COLUMNS.items():
                if output_name != "epoch":
                    float(row[source_name])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid metric row in {source}: {row}") from exc

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[source_name] for name, source_name in COLUMNS.items()})
    return len(rows)


def main() -> None:
    for filename, source in SOURCES.items():
        count = normalize(source, OUTPUT_DIR / filename)
        print(f"{filename}: copied {count} epochs from {source.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
