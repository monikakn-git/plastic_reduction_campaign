"""Render a secret-bearing Prometheus config from the local .env safely."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE_CONFIG = ROOT / "ops" / "prometheus" / "prometheus-grafana-cloud.yml"
BASE_CONFIG = ROOT / "ops" / "prometheus" / "prometheus.yml"
OUTPUT_CONFIG = ROOT / "ops" / "prometheus" / "prometheus.rendered.yml"
PLACEHOLDER = re.compile(r"\$\{([A-Z][A-Z0-9_]*)\}")
EXPECTED_REMOTE_WRITE_URL = (
    "https://prometheus-prod-43-prod-ap-south-1.grafana.net/api/prom/push"
)
EXPECTED_GRAFANA_INSTANCE = "3812093"


def _read_dotenv(path: Path) -> dict[str, str]:
    """Read simple KEY=value dotenv entries without logging their values."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, separator, value = line.partition("=")
        if not separator:
            continue
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].rstrip()
        values[key] = value
    return values


def _assert_scrapes_preserved(base: dict, cloud: dict) -> list[str]:
    if base.get("global") != cloud.get("global"):
        raise ValueError("Cloud template changed the base Prometheus global settings.")
    base_jobs = base.get("scrape_configs", [])
    cloud_jobs = cloud.get("scrape_configs", [])
    base_names = [job.get("job_name") for job in base_jobs]
    cloud_names = [job.get("job_name") for job in cloud_jobs]
    if base_names != cloud_names:
        raise ValueError("Cloud template must preserve the original scrape jobs and order.")
    fields = (
        "metrics_path",
        "scheme",
        "scrape_interval",
        "static_configs",
        "relabel_configs",
        "basic_auth",
    )
    for base_job, cloud_job in zip(base_jobs, cloud_jobs):
        if any(base_job.get(field) != cloud_job.get(field) for field in fields):
            raise ValueError(
                f"Cloud template changed scrape settings for {base_job.get('job_name')}."
            )
    return cloud_names


def main() -> int:
    dotenv_values = _read_dotenv(ROOT / ".env")
    values = {**dotenv_values, **os.environ}
    required = (
        "PROMETHEUS_METRICS_USERNAME",
        "PROMETHEUS_METRICS_PASSWORD",
        "GRAFANA_CLOUD_PROMETHEUS_URL",
        "GRAFANA_CLOUD_INSTANCE_ID",
        "GRAFANA_CLOUD_ACCESS_TOKEN",
    )
    missing = [key for key in required if not values.get(key, "").strip()]
    if missing:
        raise ValueError("Missing required .env/environment keys: " + ", ".join(missing))
    if values["GRAFANA_CLOUD_PROMETHEUS_URL"] != EXPECTED_REMOTE_WRITE_URL:
        raise ValueError("GRAFANA_CLOUD_PROMETHEUS_URL does not match the requested endpoint.")
    if values["GRAFANA_CLOUD_INSTANCE_ID"] != EXPECTED_GRAFANA_INSTANCE:
        raise ValueError("GRAFANA_CLOUD_INSTANCE_ID does not match the requested instance.")

    base = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8")) or {}
    cloud_template = SOURCE_CONFIG.read_text(encoding="utf-8")
    template_data = yaml.safe_load(cloud_template) or {}
    job_names = _assert_scrapes_preserved(base, template_data)

    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in values or not values[key].strip():
            raise ValueError(f"Missing required .env/environment key: {key}")
        # JSON quoted strings are valid YAML scalars and safely escape secrets.
        return json.dumps(values[key])

    # Some template values are already quoted; replace the whole quoted
    # placeholder to avoid producing invalid YAML such as ""secret"".
    quoted_placeholder = re.compile(r'"(\$\{[A-Z][A-Z0-9_]*\})"')

    def replace_quoted(match: re.Match[str]) -> str:
        key = PLACEHOLDER.fullmatch(match.group(1)).group(1)
        if key not in values or not values[key].strip():
            raise ValueError(f"Missing required .env/environment key: {key}")
        return json.dumps(values[key])

    rendered_text = quoted_placeholder.sub(replace_quoted, cloud_template)
    rendered_text = PLACEHOLDER.sub(replace, rendered_text)
    if PLACEHOLDER.search(rendered_text):
        raise ValueError("Rendered Prometheus config still contains unresolved placeholders.")
    rendered = yaml.safe_load(rendered_text) or {}
    remote_write = rendered.get("remote_write", [])
    if len(remote_write) != 1 or remote_write[0].get("url") != EXPECTED_REMOTE_WRITE_URL:
        raise ValueError("Rendered Prometheus config is missing the requested remote_write endpoint.")
    if remote_write[0].get("write_relabel_configs"):
        raise ValueError("Grafana Cloud remote_write must forward all scrape jobs without filtering.")
    auth = remote_write[0].get("basic_auth", {})
    if auth.get("username") != EXPECTED_GRAFANA_INSTANCE or not auth.get("password"):
        raise ValueError("Rendered Grafana Cloud remote_write authentication is incomplete.")
    if len(rendered.get("scrape_configs", [])) != 3:
        raise ValueError("Rendered Prometheus config must contain all three scrape jobs.")

    OUTPUT_CONFIG.write_text(rendered_text, encoding="utf-8", newline="\n")
    # Re-read the generated file to validate the exact artifact mounted by Compose.
    yaml.safe_load(OUTPUT_CONFIG.read_text(encoding="utf-8"))
    if PLACEHOLDER.search(OUTPUT_CONFIG.read_text(encoding="utf-8")):
        raise ValueError("Generated Prometheus config has unresolved placeholders.")
    print(f"Rendered and YAML-validated: {OUTPUT_CONFIG.relative_to(ROOT)}")
    print("Preserved scrape jobs: " + ", ".join(job_names))
    print("Grafana Cloud remote_write: all scrape jobs forwarded")
    print("Grafana Cloud remote_write authentication: configured (password redacted)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
