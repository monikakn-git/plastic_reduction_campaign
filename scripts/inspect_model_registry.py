"""List registered EcoPulse model versions and verify the champion checkpoint artifact."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlflow.exceptions import MlflowException

from src.models.registry import DEFAULT_ALIAS, DEFAULT_MODEL_NAME, _client, resolve_model
from src.tracking.mlflow_utils import get_tracking_uri


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--alias", default=DEFAULT_ALIAS)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--skip-download", action="store_true", help="List version metadata without downloading the champion artifact")
    args = parser.parse_args()
    uri = args.tracking_uri or get_tracking_uri()
    os.environ["MLFLOW_TRACKING_URI"] = uri
    client = _client(uri)

    try:
        model = client.get_registered_model(args.name)
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            parser.error(f"No registered model named {args.name!r} exists in {uri}. Register the baseline champion first.")
        raise

    versions: list[dict[str, Any]] = []
    try:
        alias_version = str(client.get_model_version_by_alias(args.name, args.alias).version)
    except MlflowException:
        alias_version = None
    for item in sorted(client.search_model_versions(f"name='{args.name}'"), key=lambda row: int(row.version)):
        tags = item.tags or {}
        versions.append({
            "version": int(item.version),
            "status": item.status,
            "architecture": tags.get("model_architecture"),
            "lifecycle_role": tags.get("lifecycle_role", "candidate"),
            "aliases": ([args.alias] if str(item.version) == alias_version else list(item.aliases or [])),
            "promotion_decision": tags.get("promotion_decision"),
            "dataset_version": tags.get("dataset_version"),
            "dataset_fingerprint": tags.get("dataset_fingerprint"),
            "training_run_id": tags.get("training_run_id"),
            "checkpoint_sha256": tags.get("checkpoint_sha256"),
            "metrics": {key: value for key, value in tags.items() if key.startswith("metric_") or key.startswith("latency_")},
            "artifact_uri": item.source,
            "run_id": item.run_id,
        })

    champion = {"version": int(alias_version), "alias": args.alias, "verification": "NOT_RUN"} if alias_version else None
    if not args.skip_download and alias_version:
        try:
            resolved = resolve_model(args.name, args.alias)
            if resolved:
                champion = {
                    "version": resolved["version"],
                    "alias": resolved["alias"],
                    "downloaded_checkpoint": str(resolved["path"]),
                    "sha256_verified": resolved["sha256"],
                    "artifact_uri": resolved["source"],
                    "verification": "PASSED",
                }
        except Exception as exc:
            champion = {"version": int(alias_version), "alias": args.alias, "verification": "FAILED", "error": str(exc)}

    report = {
        "model_name": model.name,
        "description": model.description,
        "tracking_uri": uri,
        "artifact_location": client.get_experiment_by_name("ecopulse-waste-detection").artifact_location
        if client.get_experiment_by_name("ecopulse-waste-detection") else None,
        "versions": versions,
        "champion": champion,
    }
    output = ROOT / "reports" / "model_registry_verification.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Registry verification report written to {output}")
    return 0 if args.skip_download or champion and champion.get("verification") == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
