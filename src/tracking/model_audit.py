"""Append-only, human-readable audit history for EcoPulse model lifecycle events."""
from __future__ import annotations

import argparse
import json
import os
import threading
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUDIT_PATH = Path(os.environ.get("ECOPULSE_MODEL_AUDIT_PATH", PROJECT_ROOT / "reports" / "model_audit.json"))
_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def record_event(event_type: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    """Persist a lifecycle event without storing uploaded images or secrets."""
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "event_id": f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}-{os.getpid()}",
        "event_type": event_type,
        "timestamp_utc": _now(),
        "actor": os.environ.get("BUILD_USER_ID") or os.environ.get("USERNAME") or os.environ.get("USER") or "automation",
        "details": details or {},
    }
    with _LOCK:
        try:
            payload = json.loads(AUDIT_PATH.read_text(encoding="utf-8")) if AUDIT_PATH.is_file() else {}
        except (OSError, json.JSONDecodeError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        payload.setdefault("project", "EcoPulse AI")
        payload.setdefault("schema_version", 1)
        payload.setdefault("events", [])
        if not isinstance(payload["events"], list):
            payload["events"] = []
        payload["events"].append(event)
        payload["last_updated_utc"] = event["timestamp_utc"]
        if event_type == "deployment_succeeded":
            payload["active_production"] = {**event["details"], "deployed_at_utc": event["timestamp_utc"]}
        elif event_type in {"deployment_failed", "model_rollback"}:
            payload.setdefault("active_production", {})["last_lifecycle_event"] = event
        temp_path = AUDIT_PATH.with_suffix(AUDIT_PATH.suffix + ".tmp")
        temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temp_path.replace(AUDIT_PATH)
    return event


def record_render_deployment(health_url: str, commit: str, build_number: str) -> dict[str, Any]:
    """Fetch deployment health and log the observed Render release metadata."""
    request = urllib.request.Request(health_url, headers={"User-Agent": "EcoPulse-Deployment-Audit/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        health = json.loads(response.read().decode("utf-8"))
        if response.status != 200 or health.get("status") != "healthy" or not health.get("model_loaded"):
            raise RuntimeError(f"Render health did not confirm a loaded model: {health}")

    model_path = Path(str(health.get("active_checkpoint", "")))
    details: dict[str, Any] = {
        "environment": "Render",
        "deployment_commit": commit or None,
        "jenkins_build_number": build_number or None,
        "health_url": health_url,
        "health_status": health.get("status"),
        "model_loaded": health.get("model_loaded"),
        "model_name": model_path.stem or None,
        "model_version": health.get("production_model_version"),
        "registry_model_name": health.get("registered_model_name"),
        "registry_alias": health.get("registered_model_alias"),
        "checkpoint_path": health.get("active_checkpoint"),
        "classes": health.get("classes"),
    }
    try:
        import yaml

        render_config = yaml.safe_load((PROJECT_ROOT / "render.yaml").read_text(encoding="utf-8")) or {}
        for service in render_config.get("services", []):
            if service.get("name") == "plastic_reduction_campaign-2":
                env = {item.get("key"): item.get("value") for item in service.get("envVars", [])}
                details["configured_checkpoint_url"] = env.get("WASTE_MODEL_URL")
                details["configured_checkpoint_sha256"] = env.get("WASTE_MODEL_SHA256")
                break
    except (OSError, ValueError, TypeError):
        details["render_config"] = "unavailable"
    return record_event("deployment_succeeded", details)


def review_drift(report_path: Path, decision: str, reviewer: str, note: str) -> dict[str, Any]:
    """Attach a human review decision to a generated drift report and audit log."""
    path = report_path.resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    metadata = payload.setdefault("ecopulse_metadata", {})
    review = {"decision": decision, "reviewer": reviewer, "note": note, "reviewed_at_utc": _now()}
    metadata["human_review"] = review
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    record_event("drift_reviewed", {"report": str(path), **review})
    return review


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    data = subparsers.add_parser("record-data-version", help="Record a DVC dataset release in the audit trail")
    data.add_argument("--dataset-version", required=True)
    data.add_argument("--dvc-file", type=Path, required=True)
    data.add_argument("--note", default="")
    review = subparsers.add_parser("review-drift", help="Record a human decision after examining a drift report")
    review.add_argument("--report", type=Path, required=True)
    review.add_argument("--decision", choices=("monitor", "collect_labels", "retraining_requested"), required=True)
    review.add_argument("--reviewer", required=True)
    review.add_argument("--note", default="")
    deploy = subparsers.add_parser("record-render-deployment", help="Verify Render health and record a release")
    deploy.add_argument("--health-url", required=True)
    deploy.add_argument("--commit", default=os.environ.get("GIT_COMMIT", ""))
    deploy.add_argument("--build-number", default=os.environ.get("BUILD_NUMBER", ""))
    generic = subparsers.add_parser("record-event", help="Record an approval, rollback, or other reviewed lifecycle event")
    generic.add_argument("--event", required=True)
    generic.add_argument("--details-json", default="{}", help="JSON object containing event metadata")
    args = parser.parse_args()

    if args.command == "record-data-version":
        path = args.dvc_file if args.dvc_file.is_absolute() else PROJECT_ROOT / args.dvc_file
        text = path.read_text(encoding="utf-8")
        digest = None
        for line in text.splitlines():
            normalized = line.strip().lstrip("- ")
            if normalized.startswith("md5:"):
                digest = normalized.split(":", 1)[1].strip()
                break
        record_event("dataset_version_recorded", {
            "dataset_version": args.dataset_version,
            "dvc_pointer": str(path.resolve()),
            "dvc_hash": digest,
            "note": args.note,
        })
    elif args.command == "review-drift":
        review_drift(args.report, args.decision, args.reviewer, args.note)
    else:
        if args.command == "record-render-deployment":
            record_render_deployment(args.health_url, args.commit, args.build_number)
        else:
            record_event(args.event, json.loads(args.details_json))
    print(f"Audit history updated: {AUDIT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
