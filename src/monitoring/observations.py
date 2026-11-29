"""Privacy-conscious inference summaries used by offline drift reports."""
from __future__ import annotations

import csv
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OBSERVATION_PATH = Path(os.environ.get("ECOPULSE_OBSERVATIONS_PATH", PROJECT_ROOT / "monitoring" / "inference_observations.csv"))
_LOCK = threading.Lock()
FIELDS = [
    "timestamp_utc", "model", "model_version", "image_width", "image_height",
    "total_detections", "mean_confidence", "mean_box_area_ratio",
] + [f"detections_{i}" for i in range(10)]
DATABASE_URL_ENV = "DATABASE_URL"
TABLE_NAME = "ecopulse_inference_observations"
DRIFT_FEATURE_FIELDS = [
    "image_width", "image_height", "total_detections", "mean_confidence",
    "mean_box_area_ratio",
] + [f"detections_{i}" for i in range(10)]


def summarize(result: dict[str, Any], model: str, width: int, height: int, version: int | None = None) -> dict[str, Any]:
    detections = result.get("predictions", [])
    confidences = [float(d["confidence"]) for d in detections]
    areas = []
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        areas.append(max(0.0, x2 - x1) * max(0.0, y2 - y1) / max(1, width * height))
    record: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "model_version": version or 0,
        "image_width": width,
        "image_height": height,
        "total_detections": len(detections),
        "mean_confidence": sum(confidences) / len(confidences) if confidences else 0.0,
        "mean_box_area_ratio": sum(areas) / len(areas) if areas else 0.0,
    }
    record.update({f"detections_{i}": 0 for i in range(10)})
    for detection in detections:
        class_id = int(detection["class_id"])
        if 0 <= class_id < 10:
            record[f"detections_{class_id}"] += 1
    return record


def log_observation(result: dict[str, Any], model: str, width: int, height: int, registry_info: dict[str, Any] | None) -> bool:
    record = summarize(result, model, width, height, registry_info.get("version") if registry_info else None)
    environment = os.environ.get("ECOPULSE_ENVIRONMENT", "local").strip().lower()
    if environment not in {"local", "production"}:
        environment = "local"

    database_url = os.environ.get(DATABASE_URL_ENV, "").strip()
    postgres_saved = False
    postgres_error: Exception | None = None
    if database_url:
        try:
            _insert_postgres_observation(database_url, record, environment)
            postgres_saved = True
        except Exception as exc:
            postgres_error = exc

    # Keep the CSV as a local mirror/fallback. Try it independently so a
    # Postgres outage does not prevent a local copy (or vice versa).
    csv_error: Exception | None = None
    try:
        OBSERVATION_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK:
            needs_header = not OBSERVATION_PATH.exists() or OBSERVATION_PATH.stat().st_size == 0
            with OBSERVATION_PATH.open("a", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                if needs_header:
                    writer.writeheader()
                writer.writerow(record)
    except Exception as exc:
        csv_error = exc

    if database_url:
        if not postgres_saved:
            raise RuntimeError("PostgreSQL observation persistence failed") from postgres_error
        return True
    if csv_error:
        raise RuntimeError("CSV observation persistence failed") from csv_error
    return True


def _insert_postgres_observation(database_url: str, record: dict[str, Any], environment: str) -> None:
    """Persist only numeric inference summaries; never store image/location data."""
    import psycopg
    from psycopg.types.json import Jsonb

    features = {name: record[name] for name in DRIFT_FEATURE_FIELDS}
    with psycopg.connect(database_url, connect_timeout=5, sslmode="require") as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                    id BIGSERIAL PRIMARY KEY,
                    observed_at TIMESTAMPTZ NOT NULL,
                    environment TEXT NOT NULL CHECK (environment IN ('local', 'production')),
                    model TEXT NOT NULL,
                    model_version INTEGER NOT NULL DEFAULT 0,
                    features JSONB NOT NULL
                )
                """
            )
            cursor.execute(
                f"CREATE INDEX IF NOT EXISTS {TABLE_NAME}_environment_time_idx "
                f"ON {TABLE_NAME} (environment, observed_at DESC)"
            )
            cursor.execute(
                f"""INSERT INTO {TABLE_NAME}
                    (observed_at, environment, model, model_version, features)
                    VALUES (%s, %s, %s, %s, %s)""",
                (
                    datetime.fromisoformat(record["timestamp_utc"]),
                    environment,
                    record["model"],
                    int(record["model_version"]),
                    Jsonb(features),
                ),
            )


def read_postgres_observations(environment: str, limit: int = 5000) -> list[dict[str, Any]]:
    """Read persisted summaries for the requested environment for Evidently."""
    database_url = os.environ.get(DATABASE_URL_ENV, "").strip()
    if not database_url:
        return []
    if environment not in {"local", "production"}:
        raise ValueError("Observation environment must be 'local' or 'production'.")

    import psycopg

    with psycopg.connect(database_url, connect_timeout=5, sslmode="require") as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                    id BIGSERIAL PRIMARY KEY,
                    observed_at TIMESTAMPTZ NOT NULL,
                    environment TEXT NOT NULL CHECK (environment IN ('local', 'production')),
                    model TEXT NOT NULL,
                    model_version INTEGER NOT NULL DEFAULT 0,
                    features JSONB NOT NULL
                )
                """
            )
            cursor.execute(
                f"""SELECT observed_at, model, model_version, features
                    FROM {TABLE_NAME}
                    WHERE environment = %s
                    ORDER BY observed_at DESC
                    LIMIT %s""",
                (environment, max(1, min(int(limit), 100_000))),
            )
            rows = cursor.fetchall()

    observations = []
    for observed_at, model, model_version, features in reversed(rows):
        row = {
            "timestamp_utc": observed_at.astimezone(timezone.utc).isoformat(),
            "model": model,
            "model_version": model_version,
        }
        row.update(features or {})
        observations.append(row)
    return observations


def count_postgres_observations(environment: str) -> int:
    """Total persisted inference observations for the environment (Neon row count)."""
    database_url = os.environ.get(DATABASE_URL_ENV, "").strip()
    if not database_url:
        return 0
    if environment not in {"local", "production"}:
        raise ValueError("Observation environment must be 'local' or 'production'.")
    import psycopg

    with psycopg.connect(database_url, connect_timeout=5, sslmode="require") as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                    id BIGSERIAL PRIMARY KEY,
                    observed_at TIMESTAMPTZ NOT NULL,
                    environment TEXT NOT NULL CHECK (environment IN ('local', 'production')),
                    model TEXT NOT NULL,
                    model_version INTEGER NOT NULL DEFAULT 0,
                    features JSONB NOT NULL
                )
                """
            )
            cursor.execute(
                f"""SELECT count(*) FROM {TABLE_NAME} WHERE environment = %s""",
                (environment,),
            )
            row = cursor.fetchone()
    return int(row[0]) if row else 0


def count_postgres_observations_by_model(environment: str) -> dict[str, int]:
    """Persisted observation count per model for the environment."""
    database_url = os.environ.get(DATABASE_URL_ENV, "").strip()
    if not database_url:
        return {}
    if environment not in {"local", "production"}:
        raise ValueError("Observation environment must be 'local' or 'production'.")
    import psycopg

    with psycopg.connect(database_url, connect_timeout=5, sslmode="require") as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                    id BIGSERIAL PRIMARY KEY,
                    observed_at TIMESTAMPTZ NOT NULL,
                    environment TEXT NOT NULL CHECK (environment IN ('local', 'production')),
                    model TEXT NOT NULL,
                    model_version INTEGER NOT NULL DEFAULT 0,
                    features JSONB NOT NULL
                )
                """
            )
            cursor.execute(
                f"""SELECT model, count(*) FROM {TABLE_NAME} WHERE environment = %s GROUP BY model""",
                (environment,),
            )
    return {str(model): int(count) for model, count in cursor.fetchall()}
