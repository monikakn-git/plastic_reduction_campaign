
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
    if dashboard.get("refresh") != "10s":
        raise ValueError("Grafana dashboard must refresh every 10 seconds for live monitoring.")
    if any(not isinstance(panel_id, int) for panel_id in panel_ids) or len(panel_ids) != len(set(panel_ids)):
        raise ValueError("Grafana panel IDs must be unique integers.")

    for panel in panels:
        if panel.get("datasource", {}).get("uid") != "prometheus":
            raise ValueError(f"Panel {panel.get('id')} must use the provisioned Prometheus datasource.")
        if not panel.get("targets") or any(not target.get("expr") for target in panel["targets"]):
            raise ValueError(f"Panel {panel.get('id')} is missing a PromQL expression.")

    prometheus_path = ROOT / "ops" / "prometheus" / "prometheus.yml"
    prometheus = yaml.safe_load(prometheus_path.read_text(encoding="utf-8")) or {}

    if prometheus.get("global", {}).get("scrape_interval") != "10s":
        raise ValueError("Local Prometheus must scrape the live inference API every 10 seconds.")

    api_jobs = [
        job for job in prometheus.get("scrape_configs", [])
        if job.get("job_name") == "ecopulse-api"
    ]
    targets = {
        target
        for job in api_jobs
        for group in job.get("static_configs", [])
        for target in group.get("targets", [])
    }

    if not api_jobs or "/metrics" != api_jobs[0].get("metrics_path") or "api:8000" not in targets:
        raise ValueError("Prometheus must scrape the Compose API at api:8000/metrics.")

    host_jobs = [
        job for job in prometheus.get("scrape_configs", [])
        if job.get("job_name") == "ecopulse-local-host"
    ]
    host_targets = {
        target
        for job in host_jobs
        for group in job.get("static_configs", [])
        for target in group.get("targets", [])
    }

    if not host_jobs or "host.docker.internal:8000" not in host_targets:
        raise ValueError("Prometheus must scrape a host-run local API at host.docker.internal:8000/metrics.")
    if host_jobs[0].get("basic_auth", {}).get("username") != "${PROMETHEUS_METRICS_USERNAME}":
        raise ValueError("The host-run API scrape must use the configured optional metrics credentials.")

    render_jobs = [
        job for job in prometheus.get("scrape_configs", [])
        if job.get("job_name") == "ecopulse-render"
    ]
    render_targets = {
        target
        for job in render_jobs
        for group in job.get("static_configs", [])
        for target in group.get("targets", [])
    }

    if (
        not render_jobs
        or render_jobs[0].get("scheme") != "https"
        or render_jobs[0].get("metrics_path") != "/metrics"
        or "plastic-reduction-campaign-2.onrender.com" not in render_targets
    ):
        raise ValueError("Prometheus must scrape the Render API at its HTTPS /metrics endpoint.")

    if render_jobs[0].get("basic_auth", {}).get("username") != "${PROMETHEUS_METRICS_USERNAME}":
        raise ValueError("The Render metrics scrape must use the configured metrics credentials.")

    for target in (api_jobs[0], host_jobs[0], render_jobs[0]):
        if not any(
            item.get("target_label") == "environment"
            and item.get("replacement") in {"local", "production"}
            for item in target.get("relabel_configs", [])
        ):
            raise ValueError(f"Prometheus job {target.get('job_name')} must label its environment.")

    cloud_path = ROOT / "ops" / "prometheus" / "prometheus-grafana-cloud.yml"
    cloud_config = yaml.safe_load(cloud_path.read_text(encoding="utf-8")) or {}
    remote_write = cloud_config.get("remote_write", [])

    if (
        not remote_write
        or remote_write[0].get("url") != "${GRAFANA_CLOUD_PROMETHEUS_URL}"
        or remote_write[0].get("basic_auth", {}).get("username") != "${GRAFANA_CLOUD_INSTANCE_ID}"
        or remote_write[0].get("basic_auth", {}).get("password") != "${GRAFANA_CLOUD_ACCESS_TOKEN}"
    ):
        raise ValueError("Grafana Cloud remote_write must read credentials from environment variables.")

    if remote_write[0].get("write_relabel_configs"):
        raise ValueError("Grafana Cloud remote_write must forward all Prometheus scrape jobs.")

    datasource_path = ROOT / "ops" / "grafana" / "provisioning" / "datasources" / "prometheus.yml"
    datasource_config = yaml.safe_load(datasource_path.read_text(encoding="utf-8")) or {}
    datasources = datasource_config.get("datasources", [])

    if not any(
        item.get("uid") == "prometheus"
        and item.get("url") in {
            "http://prometheus:9090",
            "${GRAFANA_PROMETHEUS_URL:-http://prometheus:9090}",
        }
        for item in datasources
    ):
        raise ValueError("Grafana must provision the Prometheus datasource at http://prometheus:9090.")

    provider_path = ROOT / "ops" / "grafana" / "provisioning" / "dashboards" / "ecopulse.yml"
    provider_config = yaml.safe_load(provider_path.read_text(encoding="utf-8")) or {}
    providers = provider_config.get("providers", [])

    if not any(
        provider.get("options", {}).get("path") == "/var/lib/grafana/dashboards"
        for provider in providers
    ):
        raise ValueError("Grafana dashboard provider path does not match the Compose dashboard mount.")

    compose_path = ROOT / "docker-compose.yml"
    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8")) or {}

    grafana_mounts = compose.get("services", {}).get("grafana", {}).get("volumes", [])

    if "./ops/grafana/provisioning:/etc/grafana/provisioning:ro" not in grafana_mounts:
        raise ValueError("Docker Compose must mount Grafana provisioning files.")
    if "./ops/grafana/dashboards:/var/lib/grafana/dashboards:ro" not in grafana_mounts:
        raise ValueError("Docker Compose must mount dashboards at the provisioned Grafana path.")

    prometheus_mounts = compose.get("services", {}).get("prometheus", {}).get("volumes", [])

    if not any(
        mount == "./ops/prometheus/prometheus.rendered.yml:/etc/prometheus/prometheus.yml:ro"
        for mount in prometheus_mounts
    ):
        raise ValueError("Docker Compose must mount the generated Prometheus configuration.")

    prometheus_command = compose.get("services", {}).get("prometheus", {}).get("command", [])

    if "--config.expand-env" in prometheus_command:
        raise ValueError("Prometheus v3.5.0 must not use the unsupported --config.expand-env flag.")

    print(
        f"Monitoring configuration is valid: {len(panels)} panels; "
        "10-second dashboard refresh and local/Render scrapes match."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
