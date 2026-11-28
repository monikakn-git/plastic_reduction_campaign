"""Use normal inherited Windows ACLs for test temporary files.

Pytest 9 creates private (0700) temp roots that are unreadable to the Jenkins
service account in this managed Windows workspace. This fixture keeps test
files under the ignored project cache, preserving the C: drive and normal ACLs.
"""
from __future__ import annotations

import shutil
import tempfile
from uuid import uuid4
from pathlib import Path

import pytest


@pytest.fixture
def tmp_path(mlflow_temp_path: None) -> Path:
    temp_root = Path(__file__).resolve().parents[1] / ".cache" / "pytest-data"
    temp_root.mkdir(parents=True, exist_ok=True)
    test_path = temp_root / f"test-{uuid4().hex}"
    test_path.mkdir()
    try:
        yield test_path
    finally:
        shutil.rmtree(test_path)


@pytest.fixture(autouse=True)
def mlflow_temp_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep MLflow's internal temporary directories on the test workspace drive."""
    from mlflow.utils import file_utils

    temp_root = Path(__file__).resolve().parents[1] / ".cache" / "pytest-data"
    temp_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tempfile, "tempdir", str(temp_root))

    def make_temp_dir(suffix: str | None = None, prefix: str | None = None, dir: str | None = None) -> str:
        path = Path(dir or temp_root) / f"{prefix or 'tmp'}{uuid4().hex}{suffix or ''}"
        path.mkdir(parents=True)
        return str(path.resolve())

    monkeypatch.setattr(tempfile, "mkdtemp", make_temp_dir)

    def create_tmp_dir() -> str:
        path = temp_root / f"mlflow-{uuid4().hex}"
        path.mkdir()
        return str(path.resolve())

    monkeypatch.setattr(file_utils, "create_tmp_dir", create_tmp_dir)

    yield

    # SQLAlchemy keeps a pooled SQLite connection alive in MLflow's tracking-store
    # registry; dispose it before pytest removes the per-test database.
    try:
        from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
        uri = __import__("os").environ.get("MLFLOW_TRACKING_URI", "")
        if uri.startswith("sqlite:"):
            for engine in SqlAlchemyStore._engine_map.values():
                engine.dispose()
    except Exception:
        pass
