"""Fetch release-only DVC/model inputs required by Jenkins quality gates."""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_POINTER = PROJECT_ROOT / "artifacts" / "datasets" / "processed.dvc"
DATASET_CONFIG = PROJECT_ROOT / "artifacts" / "datasets" / "processed" / "data.yaml"
MODEL_PATH = PROJECT_ROOT / "artifacts" / "checkpoints" / "yolo11n_best.pt"


def _render_model_source() -> tuple[str, str]:
    blueprint = yaml.safe_load((PROJECT_ROOT / "render.yaml").read_text(encoding="utf-8"))
    api = next(
        service for service in blueprint["services"]
        if any(entry.get("key") == "WASTE_MODEL_URL" for entry in service.get("envVars", []))
    )
    values = {entry["key"]: entry.get("value") for entry in api.get("envVars", []) if "key" in entry}
    url, digest = values.get("WASTE_MODEL_URL"), values.get("WASTE_MODEL_SHA256")
    if not url or not digest:
        raise ValueError("render.yaml must define WASTE_MODEL_URL and WASTE_MODEL_SHA256 for release validation")
    return url, digest.lower()


def _fetch_model(url: str, expected_sha256: str) -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix="yolo11n-", suffix=".download", dir=MODEL_PATH.parent)
    os.close(fd)
    temp_path = Path(temp_name)
    digest = hashlib.sha256()
    try:
        with urlopen(url, timeout=120) as response, temp_path.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                output.write(chunk)
        actual = digest.hexdigest()
        if actual != expected_sha256:
            raise ValueError(f"Model SHA-256 mismatch: expected {expected_sha256}, received {actual}")
        os.replace(temp_path, MODEL_PATH)
        print(f"Fetched and verified release checkpoint: {MODEL_PATH}")
    finally:
        temp_path.unlink(missing_ok=True)


def _dataset_splits_ready() -> bool:
    """Check for actual image and label files, not just stale empty folders."""
    dataset_root = PROJECT_ROOT / "artifacts" / "datasets" / "processed"
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    for split in ("train", "val", "test"):
        images_dir = dataset_root / "images" / split
        labels_dir = dataset_root / "labels" / split
        if not images_dir.is_dir() or not labels_dir.is_dir():
            return False
        if not any(path.is_file() and path.suffix.lower() in image_suffixes for path in images_dir.iterdir()):
            return False
        if not any(path.is_file() and path.suffix.lower() == ".txt" for path in labels_dir.iterdir()):
            return False
    return True


def prepare() -> None:
    if not DATASET_CONFIG.is_file() or not _dataset_splits_ready():
        if not DATASET_POINTER.is_file():
            raise FileNotFoundError(f"DVC dataset pointer is missing: {DATASET_POINTER}")
        print("Dataset files are missing; fetching the DVC-tracked processed dataset.", flush=True)
        subprocess.run(
            [sys.executable, "-m", "dvc", "pull", "--force", str(DATASET_POINTER.relative_to(PROJECT_ROOT))],
            cwd=PROJECT_ROOT,
            check=True,
        )
    if not _dataset_splits_ready():
        raise FileNotFoundError(
            "The DVC dataset is still incomplete; expected images and labels in train, val, and test splits."
        )
    if DATASET_CONFIG.is_file():
        # The checked-in DVC dataset YAML may contain a developer-machine path.
        # Rebase it to this Jenkins workspace so all split paths resolve here.
        dataset_config = yaml.safe_load(DATASET_CONFIG.read_text(encoding="utf-8"))
        dataset_config["path"] = str(DATASET_CONFIG.parent.resolve())
        DATASET_CONFIG.write_text(yaml.safe_dump(dataset_config, sort_keys=False), encoding="utf-8")
    if not MODEL_PATH.is_file():
        print("Release checkpoint is absent; downloading and verifying its configured SHA-256.", flush=True)
        _fetch_model(*_render_model_source())
    missing = [str(path) for path in (DATASET_CONFIG, MODEL_PATH) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required release inputs remain missing: " + ", ".join(missing))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        prepare()
    except Exception as exc:
        print(f"Release input preparation failed: {exc}", file=sys.stderr)
        return 1
    print("Release dataset and model checkpoint are ready for validation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
