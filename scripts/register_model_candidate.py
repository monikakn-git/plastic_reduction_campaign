"""Evaluate a trained checkpoint, seed the baseline champion, and register a challenger.

This script never trains a model. It uses the local MLflow tracking store by default.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.registry import DEFAULT_ALIAS, DEFAULT_MODEL_NAME, _client, register
from src.tracking.mlflow_utils import get_tracking_uri
from mlflow.exceptions import MlflowException


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained candidate checkpoint, usually weights/best.pt")
    parser.add_argument("--candidate-id", required=True, help="Unique version label, e.g. yolo26s_v1_15ep")
    parser.add_argument("--architecture", required=True, help="Architecture label, e.g. YOLO26s")
    parser.add_argument("--dataset-version", default="v1")
    parser.add_argument("--data", type=Path, default=ROOT / "artifacts/datasets/processed/data.yaml")
    parser.add_argument("--training-run-id", help="MLflow run ID emitted by src/models/train.py")
    parser.add_argument("--training-config", type=Path, help="YAML configuration used for training")
    parser.add_argument("--drift-report", type=Path, help="Optional drift report that initiated retraining")
    parser.add_argument("--tracking-uri", default=None, help="Defaults to the local project SQLite MLflow database")
    args = parser.parse_args()

    checkpoint = args.checkpoint if args.checkpoint.is_absolute() else ROOT / args.checkpoint
    data_yaml = args.data if args.data.is_absolute() else ROOT / args.data
    tracking_uri = args.tracking_uri or get_tracking_uri()
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri

    if not checkpoint.is_file():
        parser.error(f"Candidate checkpoint not found: {checkpoint}")
    if not data_yaml.is_file():
        parser.error(f"Dataset YAML not found: {data_yaml}")

    client = _client(tracking_uri)
    # First version is the currently deployed YOLO11n baseline. It must be
    # established before a challenger is allowed to compete for champion.
    try:
        client.get_model_version_by_alias(DEFAULT_MODEL_NAME, DEFAULT_ALIAS)
    except MlflowException as exc:
        missing_alias = exc.error_code == "RESOURCE_DOES_NOT_EXIST" or (
            "alias" in str(exc).lower() and "not found" in str(exc).lower()
        )
        if not missing_alias:
            raise
        baseline_checkpoint = ROOT / "artifacts/checkpoints/yolo11n_best.pt"
        baseline_eval = ROOT / "reports/yolo11n_best_test_evaluation.json"
        baseline_risk = ROOT / "reports/model_risk_quality_report.json"
        if not all(path.is_file() for path in (baseline_checkpoint, baseline_eval, baseline_risk)):
            raise FileNotFoundError(
                "Cannot seed the initial champion: restore the YOLO11n checkpoint and its passing "
                "reports/yolo11n_best_test_evaluation.json and reports/model_risk_quality_report.json first."
            )
        baseline_version = register(
            checkpoint=baseline_checkpoint,
            evaluation_report=baseline_eval,
            risk_report=baseline_risk,
            model_name=DEFAULT_MODEL_NAME,
            promote=True,
            alias=DEFAULT_ALIAS,
            tracking_uri=tracking_uri,
            dataset_version="v1",
            architecture="YOLO11n",
        )
        print(f"Seeded {DEFAULT_MODEL_NAME} version {baseline_version} as the initial champion.")

    # Import after selecting the tracking URI so evaluation and registry use the same store.
    from src.models.evaluate import evaluate_model
    from src.models.risk_quality_checks import evaluate_model_risk, generate_markdown_report
    from src.tracking.model_audit import record_event

    evaluation = evaluate_model(
        checkpoint_path=checkpoint,
        data_yaml_path=data_yaml,
        split="test",
        log_mlflow=True,
        report_id=args.candidate_id,
        architecture=args.architecture,
    )
    evaluation_path = ROOT / "reports" / f"{args.candidate_id}_test_evaluation.json"
    risk = evaluate_model_risk(
        model_key=args.candidate_id,
        checkpoint_path=checkpoint,
        evaluation_report_path=evaluation_path,
    )
    risk_path = ROOT / "reports" / f"{args.candidate_id}_risk_quality.json"
    risk_md_path = ROOT / "reports" / f"{args.candidate_id}_risk_quality.md"
    risk_path.write_text(json.dumps({args.candidate_id: risk}, indent=2), encoding="utf-8")
    generate_markdown_report({args.candidate_id: risk}, risk_md_path)
    if not evaluation.get("quality_gate", {}).get("passed") or not risk.get("passed"):
        record_event("model_candidate_rejected", {
            "candidate_id": args.candidate_id,
            "architecture": args.architecture,
            "checkpoint": str(checkpoint),
            "dataset_version": args.dataset_version,
            "evaluation_gate": evaluation.get("quality_gate", {}).get("decision"),
            "risk_verdict": risk.get("verdict", risk.get("reason")),
            "evaluation_report": str(evaluation_path),
            "risk_report": str(risk_path),
        })
        print(f"Candidate rejected by a quality gate. Reports: {evaluation_path}, {risk_path}")
        return 2

    version = register(
        checkpoint=checkpoint,
        evaluation_report=evaluation_path,
        risk_report=risk_path,
        model_name=DEFAULT_MODEL_NAME,
        alias=DEFAULT_ALIAS,
        tracking_uri=tracking_uri,
        dataset_version=args.dataset_version,
        training_run_id=args.training_run_id,
        training_config=args.training_config,
        drift_report=args.drift_report,
        architecture=args.architecture,
        auto_promote=True,
    )
    registered = client.get_model_version(DEFAULT_MODEL_NAME, str(version))
    print(
        f"Registered {DEFAULT_MODEL_NAME} version {version}: "
        f"role={(registered.tags or {}).get('lifecycle_role', 'candidate')}, "
        f"decision={(registered.tags or {}).get('promotion_decision', 'no promotion decision')}"
    )
    print(f"Evaluation: {evaluation_path}\nRisk audit: {risk_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
