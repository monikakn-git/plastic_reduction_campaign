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
DATASET_ROOT = PROJECT_ROOT / "artifacts" / "datasets"
DATASET_POINTERS = [
    (DATASET_ROOT / "processed.dvc", DATASET_ROOT / "processed"),
]
DATASET_CONFIG = DATASET_ROOT / "processed" / "data.yaml"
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
    """Check every image/label root referenced by the production baseline YAML."""
    if not DATASET_CONFIG.is_file():
        return False
    dataset = yaml.safe_load(DATASET_CONFIG.read_text(encoding="utf-8")) or {}
    configured_base = Path(dataset.get("path") or DATASET_CONFIG.parent)
    if not configured_base.is_absolute():
        configured_base = PROJECT_ROOT / configured_base
    try:
        configured_base.relative_to(PROJECT_ROOT)
    except ValueError:
        # The tracked DVC YAML can contain the path from the developer's
        # machine. In Jenkins, interpret its relative split paths from the
        # checked-out dataset folder instead.
        configured_base = DATASET_CONFIG.parent
    configured_base = configured_base.resolve()
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    for split in ("train", "val", "test"):
        split_value = dataset.get(split)
        split_paths = split_value if isinstance(split_value, list) else [split_value]
        if not split_value:
            return False
        for value in split_paths:
            images_dir = Path(value)
            if not images_dir.is_absolute():
                images_dir = configured_base / images_dir
            parts = list(images_dir.parts)
            if "images" not in parts:
                return False
            parts[parts.index("images")] = "labels"
            labels_dir = Path(*parts)
            if not images_dir.is_dir() or not labels_dir.is_dir():
                return False
            if not any(path.is_file() and path.suffix.lower() in image_suffixes for path in images_dir.iterdir()):
                return False
            if not any(path.is_file() and path.suffix.lower() == ".txt" for path in labels_dir.iterdir()):
                return False
    return True


def _single_dataset_splits_ready(dataset_root: Path) -> bool:
    """Avoid re-pulling the dataset when its split directories are already present."""
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    if not (dataset_root / "data.yaml").is_file():
        return False
    for split in ("train", "val", "test"):
        images_dir = dataset_root / "images" / split
        labels_dir = dataset_root / "labels" / split
        if not images_dir.is_dir() or not labels_dir.is_dir():
            return False
        if not any(p.is_file() and p.suffix.lower() in image_suffixes for p in images_dir.iterdir()):
            return False
        if not any(p.is_file() and p.suffix.lower() == ".txt" for p in labels_dir.iterdir()):
            return False
    return True


def prepare() -> None:
    if not DATASET_CONFIG.is_file() or not _dataset_splits_ready():
        missing_pointers = [pointer for pointer, _ in DATASET_POINTERS if not pointer.is_file()]
        if missing_pointers:
            raise FileNotFoundError("DVC dataset pointer(s) missing: " + ", ".join(map(str, missing_pointers)))
        print("Dataset files are missing; fetching the version 1 production baseline from DVC.", flush=True)
        for pointer, target_root in DATASET_POINTERS:
            if _single_dataset_splits_ready(target_root):
                continue
            subprocess.run(
                [sys.executable, "-m", "dvc", "pull", "--force", str(pointer.relative_to(PROJECT_ROOT))],
                cwd=PROJECT_ROOT,
                check=True,
            )
    if not _dataset_splits_ready():
        raise FileNotFoundError(
            "The production DVC dataset is incomplete; expected images and labels in train, val, and test splits."
        )
    if DATASET_CONFIG.is_file():
        # Rebase relative split paths to the current workspace's processed folder.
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
