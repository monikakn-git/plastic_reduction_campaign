"""Use OpenRouter to enrich rule-based waste assessments with grounded text."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-4o-mini"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _strings(value: Any, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip()[:280] for item in value if isinstance(item, str) and item.strip()][:limit]


def _campaign(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return {
        "name": str(value.get("name", "")).strip()[:100],
        "objective": str(value.get("objective", "")).strip()[:280],
        "target_group": str(value.get("target_group", "")).strip()[:200],
        "activities": _strings(value.get("activities"), 6),
        "resources": _strings(value.get("resources"), 6),
        "success_indicators": _strings(value.get("success_indicators"), 4),
    }


def enrich_assessment(assessment: dict[str, Any]) -> dict[str, Any]:
    """Return AI-written impact/recommendations/campaign or the rules fallback.

    Only class counts and the already calculated severity are sent. No image,
    filename, site identifier, coordinates, or credential is included in the body.
    The model cannot alter the deterministic severity or alert decision.
    """
    # Local development can use .env; environment variables supplied by Render
    # or Docker take precedence and secrets are never loaded from committed files.
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        return {**assessment, "ai_enrichment": {"provider": "rules", "available": False}}

    model = os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    safe_input = {
        "category_counts": assessment.get("category_counts", {}),
        "waste_object_count": assessment.get("waste_object_count", 0),
        "severity_level": assessment.get("severity", {}).get("level", "low"),
        "thresholds": assessment.get("severity", {}).get("thresholds", {}),
        "prior_site_inspections": assessment.get("severity", {}).get("prior_site_inspections", 0),
        "recurring_hotspot": assessment.get("severity", {}).get("recurring_hotspot", False),
    }
    system_prompt = (
        "You are EcoPulse's community cleanup planning assistant. Use only the supplied detection counts. "
        "Do not change severity or claim waste weight, contamination, disease, toxic exposure, or a confirmed health outcome. "
        "Describe health and environmental items only as potential concerns requiring field verification. "
        "Use prior inspection count only to prioritize follow-up for recurring hotspots. Do not infer a location, cause, or material not present in the counts. Return only a JSON object with keys: "
        "environmental_impacts (array, max 3), potential_health_concerns (array, max 3), recommendations "
        "(array, max 5), campaign (object with name, objective, target_group, activities array, resources array, "
        "success_indicators array). Keep each item short and actionable."
    )
    body = json.dumps({
        "model": model,
        "temperature": 0.2,
        "max_tokens": 650,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(safe_input, separators=(",", ":"))},
        ],
    }).encode("utf-8")
    request = Request(
        OPENROUTER_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": os.environ.get(
                "OPENROUTER_SITE_URL", "https://plastic-reduction-campaign-2.onrender.com"
            ),
            "X-Title": "EcoPulse AI",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=18) as response:
            payload = json.loads(response.read(128_000).decode("utf-8"))
        content = payload["choices"][0]["message"]["content"]
        generated = json.loads(content)
        campaign = _campaign(generated.get("campaign"))
        enriched = {
            **assessment,
            "impact": {
                "environmental": _strings(generated.get("environmental_impacts"), 3)
                or assessment["impact"]["environmental"],
                "health": _strings(generated.get("potential_health_concerns"), 3)
                or assessment["impact"]["health"],
                "disclaimer": assessment["impact"]["disclaimer"],
            },
            "recommendations": _strings(generated.get("recommendations"), 5)
            or assessment["recommendations"],
            "campaign": {**assessment["campaign"], **{k: v for k, v in campaign.items() if v}},
            "ai_enrichment": {"provider": "openrouter", "model": model, "available": True},
        }
        return enriched
    except (HTTPError, URLError, TimeoutError, OSError, KeyError, IndexError, TypeError, ValueError):
        return {**assessment, "ai_enrichment": {"provider": "rules", "available": False}}
