"""Explainable waste severity, impact, recommendation, and campaign rules."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RULES_PATH = PROJECT_ROOT / "configs" / "decision_support.yaml"
NON_WASTE_CLASSES = {"trash_bin"}
SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2, "critical": 3}


def load_rules() -> dict[str, Any]:
    with RULES_PATH.open("r", encoding="utf-8") as source:
        return yaml.safe_load(source) or {}


def default_thresholds() -> dict[str, int]:
    configured = load_rules().get("severity_thresholds", {})
    return {
        "medium": int(configured.get("medium", 10)),
        "high": int(configured.get("high", 20)),
        "critical": int(configured.get("critical", 40)),
    }


def default_category_thresholds() -> dict[str, dict[str, int]]:
    """Return configured per-category overrides for the UI and API clients."""
    overrides = load_rules().get("severity_thresholds", {}).get("category_overrides", {})
    return {
        str(category): {str(level): int(value) for level, value in thresholds.items()}
        for category, thresholds in overrides.items()
    }


def default_category_coverage_thresholds() -> dict[str, dict[str, int]]:
    """Return image-box coverage thresholds, expressed as percentages."""
    overrides = load_rules().get("severity_thresholds", {}).get(
        "category_coverage_thresholds_percent", {}
    )
    return {
        str(category): {str(level): int(value) for level, value in thresholds.items()}
        for category, thresholds in overrides.items()
    }


def _level_for_count(count: int, thresholds: dict[str, int]) -> str:
    if count >= thresholds["critical"]:
        return "critical"
    if count >= thresholds["high"]:
        return "high"
    if count >= thresholds["medium"]:
        return "medium"
    return "low"


def assess_detections(
    predictions: list[dict[str, Any]],
    medium_threshold: int | None = None,
    high_threshold: int | None = None,
    critical_threshold: int | None = None,
    category_threshold_overrides: dict[str, dict[str, int]] | None = None,
    recurrence_count: int = 0,
    image_width: int | None = None,
    image_height: int | None = None,
    category_coverage_threshold_overrides: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    rules = load_rules()
    configured = rules.get("severity_thresholds", {})
    thresholds = {
        "medium": int(medium_threshold or configured.get("medium", 10)),
        "high": int(high_threshold or configured.get("high", 20)),
        "critical": int(critical_threshold or configured.get("critical", 40)),
    }
    if not (0 < thresholds["medium"] < thresholds["high"] < thresholds["critical"]):
        raise ValueError("Severity thresholds must satisfy 0 < medium < high < critical")
    counts: dict[str, int] = {}
    for item in predictions:
        name = str(item.get("class_name", "unknown")).strip().lower()
        counts[name] = counts.get(name, 0) + 1
    waste_counts = {key: value for key, value in counts.items() if key not in NON_WASTE_CLASSES}
    # A pile box represents an area of accumulated waste, not one individual
    # piece. Keep it in category/impact logic, but exclude it from item totals.
    loose_waste_counts = {key: value for key, value in waste_counts.items() if key != "pile"}
    total_waste_objects = sum(loose_waste_counts.values())

    total_level = _level_for_count(total_waste_objects, thresholds)
    severity_candidates = [{
        "level": total_level,
        "reason": f"{total_waste_objects} waste objects",
        "count": total_waste_objects,
        "category": None,
        "threshold": thresholds.get(total_level),
    }]
    all_category_overrides = {
        category: dict(values)
        for category, values in configured.get("category_overrides", {}).items()
    }
    for category, values in (category_threshold_overrides or {}).items():
        all_category_overrides.setdefault(category, {}).update(values)
    for class_name, override in all_category_overrides.items():
        count = waste_counts.get(class_name, 0)
        class_thresholds = {
            key: int(override.get(key, thresholds[key]))
            for key in ("medium", "high", "critical")
        }
        if count:
            level = _level_for_count(count, class_thresholds)
            severity_candidates.append({
                "level": level,
                "reason": f"{count} {class_name.replace('_', ' ')} objects",
                "count": count,
                "category": class_name,
                "threshold": class_thresholds.get(level),
                "metric": "count",
                "value": count,
            })
    if image_width and image_height and image_width > 0 and image_height > 0:
        pile_boxes = [
            item for item in predictions
            if str(item.get("class_name", "")).strip().lower() == "pile"
            and isinstance(item.get("bbox"), (list, tuple)) and len(item["bbox"]) >= 4
        ]
        pile_coverage = max((
            max(0.0, min(image_width, float(item["bbox"][2])) - max(0.0, float(item["bbox"][0])))
            * max(0.0, min(image_height, float(item["bbox"][3])) - max(0.0, float(item["bbox"][1])))
            / (image_width * image_height)
            for item in pile_boxes
        ), default=0.0)
        coverage_thresholds = {
            category: dict(values)
            for category, values in rules.get("severity_thresholds", {}).get(
                "category_coverage_thresholds_percent", {}
            ).items()
        }
        for category, values in (category_coverage_threshold_overrides or {}).items():
            coverage_thresholds.setdefault(category, {}).update(values)
        pile_limits = coverage_thresholds.get("pile", {"medium": 10, "high": 25, "critical": 45})
        pile_limits = {level: int(pile_limits.get(level, default)) for level, default in (("medium", 10), ("high", 25), ("critical", 45))}
        if not (0 < pile_limits["medium"] < pile_limits["high"] < pile_limits["critical"] <= 100):
            raise ValueError("Pile coverage thresholds must satisfy 0 < medium < high < critical <= 100 percent")
        coverage_percent = round(pile_coverage * 100, 1) if pile_boxes else None
        coverage_level = _level_for_count(int(coverage_percent or 0), pile_limits)
        if coverage_percent is not None and coverage_percent >= pile_limits["medium"]:
            severity_candidates.append({
                "level": coverage_level,
                "reason": f"pile detection box covers {coverage_percent:g}% of the image",
                "count": 1,
                "category": "pile",
                "threshold": pile_limits.get(coverage_level),
                "metric": "coverage",
                "value": coverage_percent,
            })
    else:
        coverage_percent = None
    driver = max(severity_candidates, key=lambda item: SEVERITY_ORDER[item["level"]])
    severity, reason = driver["level"], driver["reason"]
    alert = severity in {"high", "critical"}
    impact_rules = rules.get("impacts", {})
    environmental: list[str] = []
    health: list[str] = []
    for class_name, count in sorted(waste_counts.items(), key=lambda item: item[1], reverse=True):
        if count <= 0:
            continue
        impact = impact_rules.get(class_name, {})
        environmental.extend(impact.get("environmental", []))
        health.extend(impact.get("health", []))
    if not environmental:
        environmental = ["No waste objects met the selected confidence threshold."]
    if not health:
        health = ["No immediate sanitation concern was inferred from the detected objects."]

    recommendations = _recommendations(waste_counts, severity)
    recurrence_count = max(0, int(recurrence_count))
    if recurrence_count > 0:
        recommendations.insert(0, "Prioritize this recurring hotspot and check whether earlier cleanup actions were completed.")
        recommendations = list(dict.fromkeys(recommendations))[:5]
    site_label = "this location"
    dominant = max(waste_counts, key=waste_counts.get) if waste_counts else None
    campaign_name = (
        "Plastic-Free Neighbourhood Drive"
        if any(key in waste_counts for key in ("bottle", "plastic_bag", "sachet", "straw"))
        else "Community Waste Cleanup Drive"
    )
    campaign = {
        "name": campaign_name,
        "objective": "Reduce visible waste and improve local collection and segregation.",
        "priority": severity,
        "target_group": "Residents, shopkeepers, local volunteers, and waste collection teams",
        "activities": [
            "Community cleanup and safe collection",
            "Waste segregation and recyclable material recovery",
            "Awareness posters or a short community workshop",
            "Review waste-bin placement at recurring locations",
        ],
        "resources": ["Collection bags", "Reusable gloves", "Sorting bins", "Volunteer team"],
        "success_indicators": [
            "Change in detected waste counts in a follow-up image",
            "Amount collected and correctly segregated (recorded by the field team)",
            "Community participation",
        ],
        "recurring_hotspot": recurrence_count > 0,
        "prior_inspections": recurrence_count,
        "review_required": True,
        "dominant_waste_type": dominant,
    }
    if driver.get("metric") == "coverage":
        alert_message = (
            f"{severity.title()} pile severity: the detected pile box covers "
            f"{coverage_percent:g}% of the image at {site_label}. A field inspection is recommended."
        )
    elif alert:
        alert_message = (
            f"{severity.title()} waste accumulation alert: {total_waste_objects} individually detected waste objects at {site_label}. "
            "A field inspection is recommended."
        )
    elif severity == "medium":
        alert_message = f"Waste accumulation is at a monitoring level ({total_waste_objects} individually detected objects); review the recommendations."
    else:
        alert_message = f"Low individually detected accumulation ({total_waste_objects} objects); continue normal monitoring."

    return {
        "waste_object_count": total_waste_objects,
        "category_counts": counts,
        "waste_category_count": len(waste_counts),
        "severity": {
            "level": severity,
            "label": severity.upper(),
            "alert": alert,
            "reason": reason,
            "message": alert_message,
            "thresholds": thresholds,
            "driver_count": driver["count"],
            "driver_category": driver["category"],
            "trigger_threshold": driver["threshold"],
            "prior_site_inspections": recurrence_count,
            "recurring_hotspot": recurrence_count > 0,
            "driver_metric": driver.get("metric", "count"),
            "driver_value": driver.get("value", driver["count"]),
            "pile_box_coverage_percent": coverage_percent,
        },
        "impact": {
            "environmental": list(dict.fromkeys(environmental)),
            "health": list(dict.fromkeys(health)),
            "disclaimer": "These are potential concerns inferred from detected categories, not confirmed contamination or health outcomes. Verify conditions in the field.",
        },
        "recommendations": recommendations,
        "campaign": campaign,
        "measurement_note": "Object counts are not a measurement of waste weight or volume.",
    }


def _recommendations(counts: dict[str, int], severity: str) -> list[str]:
    actions: list[str] = []
    plastic_count = sum(counts.get(name, 0) for name in ("bottle", "plastic_bag", "sachet", "straw", "cup"))
    if severity in {"high", "critical"}:
        actions.append("Arrange a field inspection and schedule waste collection at this location.")
    if plastic_count:
        actions.append("Separate recyclable plastic from mixed waste and route it to an appropriate collection stream.")
    if counts.get("pile", 0) or severity in {"high", "critical"}:
        actions.append("Check drainage and sanitation conditions during the site inspection.")
    if counts.get("face_mask", 0) or counts.get("rope", 0):
        actions.append("Use suitable protective equipment when collecting masks, rope, or mixed litter.")
    if counts.get("trash_bin", 0) == 0:
        actions.append("Consider adding or relocating a waste bin if this site repeatedly accumulates litter.")
    if not actions:
        actions.append("Continue routine monitoring and keep waste collection points accessible.")
    actions.append("If accumulation recurs, organize a community cleanup and disposal-awareness activity.")
    return list(dict.fromkeys(actions[:5]))
