"""Check that the provisioned Prometheus and Grafana files agree."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    dashboard_path = ROOT / "ops" / "grafana" / "dashboards" / "ecopulse-api.json"
    dashboard = json.loads(dashboard_path.read_text(encoding="utf-8"))
    panels = dashboard.get("panels", [])
    panel_ids = [panel.get("id") for panel in panels]
    if not dashboard.get("uid") or not panels:
        raise ValueError("Grafana dashboard must have a UID and at least one panel.")
    if any(not isinstance(panel_id, int) for panel_id in panel_ids) or len(panel_ids) != len(set(panel_ids)):
        raise ValueError("Grafana panel IDs must be unique integers.")
    for panel in panels:
        if panel.get("datasource", {}).get("uid") != "prometheus":
            raise ValueError(f"Panel {panel.get('id')} must use the provisioned Prometheus datasource.")
        if not panel.get("targets") or any(not target.get("expr") for target in panel["targets"]):
            raise ValueError(f"Panel {panel.get('id')} is missing a PromQL expression.")

    prometheus_path = ROOT / "ops" / "prometheus" / "prometheus.yml"
    prometheus = yaml.safe_load(prometheus_path.read_text(encoding="utf-8")) or {}
    api_jobs = [job for job in prometheus.get("scrape_configs", []) if job.get("job_name") == "ecopulse-api"]
    targets = {
        target
        for job in api_jobs
        for group in job.get("static_configs", [])
        for target in group.get("targets", [])
    }
    if not api_jobs or "/metrics" != api_jobs[0].get("metrics_path") or "api:8000" not in targets:
        raise ValueError("Prometheus must scrape the Compose API at api:8000/metrics.")

    datasource_path = ROOT / "ops" / "grafana" / "provisioning" / "datasources" / "prometheus.yml"
    datasource_config = yaml.safe_load(datasource_path.read_text(encoding="utf-8")) or {}
    datasources = datasource_config.get("datasources", [])
    if not any(
        item.get("uid") == "prometheus" and item.get("url") == "http://prometheus:9090"
        for item in datasources
    ):
        raise ValueError("Grafana must provision the Prometheus datasource at http://prometheus:9090.")

    provider_path = ROOT / "ops" / "grafana" / "provisioning" / "dashboards" / "ecopulse.yml"
    provider_config = yaml.safe_load(provider_path.read_text(encoding="utf-8")) or {}
    providers = provider_config.get("providers", [])
    if not any(provider.get("options", {}).get("path") == "/var/lib/grafana/dashboards" for provider in providers):
        raise ValueError("Grafana dashboard provider path does not match the Compose dashboard mount.")

    compose_path = ROOT / "docker-compose.yml"
    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8")) or {}
    grafana_mounts = compose.get("services", {}).get("grafana", {}).get("volumes", [])
    if "./ops/grafana/provisioning:/etc/grafana/provisioning:ro" not in grafana_mounts:
        raise ValueError("Docker Compose must mount Grafana provisioning files.")
    if "./ops/grafana/dashboards:/var/lib/grafana/dashboards:ro" not in grafana_mounts:
        raise ValueError("Docker Compose must mount dashboards at the provisioned Grafana path.")
    prometheus_mounts = compose.get("services", {}).get("prometheus", {}).get("volumes", [])
    if "./ops/prometheus/prometheus.yml:/etc/prometheus/prometheus.yml:ro" not in prometheus_mounts:
        raise ValueError("Docker Compose must mount the checked-in Prometheus scrape configuration.")

    print(f"Monitoring configuration is valid: {len(panels)} Grafana panels; Prometheus API scrape and datasource match.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
