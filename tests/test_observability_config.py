"""Prometheus, Grafana and alerting provisioning: parsed and checked against the API's metrics.

These tests read the files as committed. They check that every query names a metric the Model
API really exposes, that the ``API degraded`` rule encodes the plan's thresholds (error rate
> 5% over 5 min or p95 > 1 s), and that the Compose services wire the files in read-only.
"""

import json
import re
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from jerisk.api.main import create_app

ROOT = Path(__file__).resolve().parent.parent
PROVISIONING = ROOT / "grafana" / "provisioning"

PROMETHEUS_UID = "prometheus"
POSTGRES_UID = "jerisk-postgres"
CONTACT_POINT = "alert-sink"
ALERT_SINK_URL = "http://alert-sink:8080/alerts"

# The alert measures user traffic: /score only (health probes and scrapes would dilute it). Both
# queries answer 0 when there is no scoring traffic, so "no data" can only mean a broken query.
SCORE_5XX = 'sum(rate(api_requests_total{endpoint="/score",status=~"5.."}[5m]))'
SCORE_ALL = 'sum(rate(api_requests_total{endpoint="/score"}[5m]))'
ERROR_RATE_EXPR = f"({SCORE_5XX} or vector(0)) / (({SCORE_ALL} > 0) or vector(1))"
# histogram_quantile answers NaN (not an empty result) once /score has been idle for 5 minutes
# after serving traffic; ">= 0" drops that NaN sample so "or vector(0)" applies. Without it,
# Grafana evaluates "$A > 0.05 || $B > 1" to NaN and the rule goes to Alerting.
P95_EXPR = (
    "(histogram_quantile(0.95, sum by (le) "
    '(rate(api_request_latency_seconds_bucket{endpoint="/score"}[5m]))) >= 0) or vector(0)'
)
# 1 when the API was up within the last day and its latest scrape failed, 0 otherwise (also 0
# while the API has never been up, e.g. during the first start's training). Empty only when
# Prometheus has no "up" series for the job at all.
API_DOWN_EXPR = '(up{job="api"} == bool 0) * (max_over_time(up{job="api"}[1d]) == bool 1)'

GRAFANA_IMAGE = "grafana/grafana:13.3.1"
PROMETHEUS_IMAGE = "prom/prometheus:v3.16.0"

# Wording rule (plan Global Constraints): an alert never asserts fraud.
FORBIDDEN_WORDS = re.compile(r"fraud", re.IGNORECASE)


def load_yaml(path: Path):
    return yaml.safe_load(path.read_text())


@pytest.fixture(scope="module")
def exposed_samples(tmp_path_factory) -> set[str]:
    """Sample names on the API's /metrics, after one request (labelled series exist only then).

    The client is used without its lifespan, so the model holder never contacts MLflow.
    """
    db_path = tmp_path_factory.mktemp("api") / "api.db"
    client = TestClient(create_app(database_url=f"sqlite:///{db_path}", refresh_seconds=3600))
    client.get("/health")
    families = text_string_to_metric_families(client.get("/metrics").text)
    return {sample.name for family in families for sample in family.samples}


@pytest.fixture(scope="module")
def dashboard() -> dict:
    return json.loads((PROVISIONING / "dashboards" / "je-risk.json").read_text())


@pytest.fixture(scope="module")
def rules() -> dict:
    groups = load_yaml(PROVISIONING / "alerting" / "alerts.yml")["groups"]
    return {rule["title"]: rule for group in groups for rule in group["rules"]}


@pytest.fixture(scope="module")
def compose() -> dict:
    return load_yaml(ROOT / "docker-compose.yml")


def api_metric_names(expr: str) -> set[str]:
    return set(re.findall(r"\b(api_[a-z_]+)\b", expr))


def dashboard_targets(dashboard: dict) -> list[tuple[str, dict]]:
    return [(panel["title"], t) for panel in dashboard["panels"] for t in panel.get("targets", [])]


# --- Prometheus ----------------------------------------------------------------------------


def test_prometheus_scrapes_the_api_and_itself():
    config = load_yaml(ROOT / "prometheus" / "prometheus.yml")
    jobs = {job["job_name"]: job for job in config["scrape_configs"]}
    assert set(jobs) == {"api", "prometheus"}
    assert jobs["api"]["static_configs"] == [{"targets": ["api:8000"]}]
    # metrics_path defaults to /metrics, the path the API serves.
    assert jobs["api"].get("metrics_path", "/metrics") == "/metrics"
    assert jobs["prometheus"]["static_configs"] == [{"targets": ["localhost:9090"]}]


# --- Grafana data sources and dashboard provider -----------------------------------------


def test_datasources():
    config = load_yaml(PROVISIONING / "datasources" / "datasources.yml")
    assert config["apiVersion"] == 1
    sources = {source["uid"]: source for source in config["datasources"]}
    assert set(sources) == {PROMETHEUS_UID, POSTGRES_UID}
    prometheus = sources[PROMETHEUS_UID]
    assert (prometheus["type"], prometheus["url"]) == ("prometheus", "http://prometheus:9090")
    assert prometheus["isDefault"] is True
    postgres = sources[POSTGRES_UID]
    assert (postgres["type"], postgres["url"]) == ("grafana-postgresql-datasource", "postgres:5432")
    assert postgres["jsonData"]["database"] == "jerisk"
    # The read-only role (db/zz-grafana-readonly.sh), never the owner account; its credentials
    # come from the environment (dev defaults in docker-compose.yml), never literals.
    assert postgres["user"] == "$GRAFANA_PG_USER"
    assert postgres["secureJsonData"]["password"] == "$GRAFANA_PG_PASSWORD"


def test_dashboard_provider_points_at_the_mounted_directory():
    config = load_yaml(PROVISIONING / "dashboards" / "dashboards.yml")
    [provider] = config["providers"]
    assert provider["type"] == "file"
    assert provider["options"]["path"] == "/etc/grafana/provisioning/dashboards"


# --- Dashboard -----------------------------------------------------------------------------


def test_dashboard_identity(dashboard):
    assert dashboard["uid"] == "je-risk"
    assert dashboard["title"] == "JE risk sampling"


def test_dashboard_has_the_prometheus_panels(dashboard):
    titles = {panel["title"] for panel in dashboard["panels"]}
    assert {
        "Request rate",
        "Latency p50 / p95",
        "Error rate",
        "Model refresh failures",
    } <= titles


def test_dashboard_queries_reference_metrics_the_api_exposes(dashboard, exposed_samples):
    targets = dashboard_targets(dashboard)
    assert targets
    for title, target in targets:
        assert target["datasource"] == {"type": "prometheus", "uid": PROMETHEUS_UID}, title
        names = api_metric_names(target["expr"])
        assert names, f"{title}: query names no api_ metric"
        assert names <= exposed_samples, f"{title}: {names - exposed_samples} not exposed"


def test_dashboard_latency_panel_shows_p50_and_p95(dashboard):
    [panel] = [p for p in dashboard["panels"] if p["title"] == "Latency p50 / p95"]
    quantiles = sorted(
        re.match(r"histogram_quantile\((0\.\d+),", t["expr"]).group(1) for t in panel["targets"]
    )
    assert quantiles == ["0.50", "0.95"]
    for target in panel["targets"]:
        assert "api_request_latency_seconds_bucket" in target["expr"]
        # Split by endpoint, so the /score line is the one the alert watches.
        assert "sum by (le, endpoint)" in target["expr"]
        assert "{{endpoint}}" in target["legendFormat"]


def test_dashboard_error_rate_is_split_by_endpoint(dashboard):
    [panel] = [p for p in dashboard["panels"] if p["title"] == "Error rate"]
    [target] = panel["targets"]
    assert 'api_requests_total{status=~"5.."}[5m]' in target["expr"]
    assert "sum by (endpoint)" in target["expr"]
    assert target["legendFormat"] == "{{endpoint}}"
    # An idle endpoint has no series rather than 0/0 = NaN.
    assert target["expr"].endswith("/ (sum by (endpoint) (rate(api_requests_total[5m])) > 0)")


def test_dashboard_panel_ids_are_unique(dashboard):
    ids = [panel["id"] for panel in dashboard["panels"]]
    assert len(ids) == len(set(ids))


# --- Alerting ------------------------------------------------------------------------------


def test_api_degraded_rule(rules, exposed_samples):
    rule = rules["API degraded"]
    queries = {query["refId"]: query for query in rule["data"]}
    assert set(queries) == {"A", "B", "C"}
    assert rule["condition"] == "C"

    error_rate, p95, condition = queries["A"], queries["B"], queries["C"]
    for query, expr in ((error_rate, ERROR_RATE_EXPR), (p95, P95_EXPR)):
        assert query["datasourceUid"] == PROMETHEUS_UID
        assert query["model"]["expr"] == expr
        assert query["model"]["instant"] is True
        assert api_metric_names(expr) <= exposed_samples
    # No query can answer NaN: a NaN operand makes the math condition NaN, which alerts.
    assert ") >= 0) or vector(0)" in p95["model"]["expr"]
    assert "> 0) or vector(1)" in error_rate["model"]["expr"]
    # Error rate above 5% over 5 min, or p95 latency above 1 s.
    assert condition["datasourceUid"] == "__expr__"
    assert condition["model"]["type"] == "math"
    assert condition["model"]["expression"] == "$A > 0.05 || $B > 1"
    # A short pending period against flapping; missing data never reads as healthy.
    assert rule["for"] == "1m"
    assert rule["noDataState"] == "Alerting"
    assert rule["execErrState"] == "Error"


def test_api_down_rule(rules):
    rule = rules["API down"]
    queries = {query["refId"]: query for query in rule["data"]}
    assert set(queries) == {"A", "B"}
    assert rule["condition"] == "B"
    up, condition = queries["A"], queries["B"]
    assert up["datasourceUid"] == PROMETHEUS_UID
    assert up["model"]["expr"] == API_DOWN_EXPR
    assert up["model"]["instant"] is True
    # The job name is the API's scrape job in prometheus.yml.
    jobs = load_yaml(ROOT / "prometheus" / "prometheus.yml")["scrape_configs"]
    assert {"job_name": "api", "static_configs": [{"targets": ["api:8000"]}]} in jobs
    assert condition["model"]["type"] == "math"
    assert condition["model"]["expression"] == "$A == 1"
    assert rule["for"] == "1m"
    # No "up" series at all (target missing) is not healthy either.
    assert rule["noDataState"] == "Alerting"
    assert rule["execErrState"] == "Error"
    assert rule["labels"] == {"severity": "critical"}


def test_api_rules_share_the_group_and_the_contact_point():
    groups = load_yaml(PROVISIONING / "alerting" / "alerts.yml")["groups"]
    [group] = [g for g in groups if g["name"] == "api"]
    assert {rule["title"] for rule in group["rules"]} == {"API degraded", "API down"}
    for rule in group["rules"]:
        # No per-rule notification settings: the root policy sends everything to alert-sink.
        assert "notification_settings" not in rule


def test_rule_labels_route_to_the_sink(rules):
    rule = rules["API degraded"]
    assert rule["labels"] == {"severity": "warning"}
    assert rule["dashboardUid"] == "je-risk"


def test_only_part_one_alerts_are_provisioned(rules):
    # Part 2 (after the monitoring tables merge) adds "Possible manipulation — investigate" and
    # "Retraining triggered".
    assert set(rules) == {"API degraded", "API down"}


def test_contact_point_is_the_alert_sink_webhook():
    config = load_yaml(PROVISIONING / "alerting" / "contact-points.yml")
    [contact_point] = config["contactPoints"]
    assert contact_point["name"] == CONTACT_POINT
    [receiver] = contact_point["receivers"]
    assert receiver["type"] == "webhook"
    assert receiver["settings"]["url"] == ALERT_SINK_URL
    assert receiver["settings"]["httpMethod"] == "POST"


def test_notification_policy_routes_everything_to_the_sink():
    config = load_yaml(PROVISIONING / "alerting" / "notification-policies.yml")
    [policy] = config["policies"]
    assert policy["receiver"] == CONTACT_POINT
    assert "routes" not in policy


def test_alerting_and_dashboard_wording_never_asserts_fraud():
    for path in [
        *sorted((PROVISIONING / "alerting").glob("*.yml")),
        PROVISIONING / "dashboards" / "je-risk.json",
    ]:
        assert not FORBIDDEN_WORDS.search(path.read_text()), path


def test_every_provisioning_file_declares_api_version_1():
    for path in sorted(PROVISIONING.glob("*/*.yml")):
        assert load_yaml(path)["apiVersion"] == 1, path


# --- Compose -------------------------------------------------------------------------------


def test_compose_images_are_pinned(compose):
    services = compose["services"]
    assert services["grafana"]["image"] == GRAFANA_IMAGE
    assert services["prometheus"]["image"] == PROMETHEUS_IMAGE
    assert services["alert-sink"]["build"] == {"context": "alert_sink"}


@pytest.mark.parametrize(
    ("service", "port"),
    [
        ("prometheus", "127.0.0.1:${PROMETHEUS_PORT:-9090}:9090"),
        ("grafana", "127.0.0.1:${GRAFANA_PORT:-3000}:3000"),
    ],
)
def test_compose_ports_are_loopback_with_defaults(compose, service, port):
    assert compose["services"][service]["ports"] == [port]


def test_alert_sink_has_no_host_port(compose):
    assert "ports" not in compose["services"]["alert-sink"]


@pytest.mark.parametrize("service", ["prometheus", "grafana", "alert-sink"])
def test_compose_services_have_healthchecks(compose, service):
    assert compose["services"][service]["healthcheck"]["test"]


def test_compose_mounts_configuration_read_only(compose):
    services = compose["services"]
    assert (
        "./prometheus/prometheus.yml:/etc/prometheus/prometheus.yml:ro"
        in (services["prometheus"]["volumes"])
    )
    # One mount per provisioned kind: the image's other provisioning directories (plugins,
    # access-control) stay in place, so Grafana does not log a missing-directory error.
    for kind in ("datasources", "dashboards", "alerting"):
        mount = f"./grafana/provisioning/{kind}:/etc/grafana/provisioning/{kind}:ro"
        assert mount in services["grafana"]["volumes"]


def test_grafana_links_follow_the_configured_port(compose):
    environment = compose["services"]["grafana"]["environment"]
    assert environment["GF_SERVER_ROOT_URL"] == "http://localhost:${GRAFANA_PORT:-3000}/"


def test_compose_grafana_variables_have_dev_defaults(compose):
    environment = compose["services"]["grafana"]["environment"]
    for value in environment.values():
        for variable in re.findall(r"\$\{([^}]*)\}", str(value)):
            assert ":-" in variable, variable


def test_cd_publishes_the_alert_sink_image():
    workflow = load_yaml(ROOT / ".github" / "workflows" / "cd.yml")
    matrix = workflow["jobs"]["publish"]["strategy"]["matrix"]["include"]
    assert {
        "name": "alert-sink",
        "context": "alert_sink",
        "dockerfile": "alert_sink/Dockerfile",
    } in (matrix)


# --- Read-only database role for Grafana ---------------------------------------------------

READONLY_SCRIPT = ROOT / "db" / "zz-grafana-readonly.sh"
INITDB = "/docker-entrypoint-initdb.d/"


def test_grafana_gets_only_the_read_only_credentials(compose):
    environment = compose["services"]["grafana"]["environment"]
    assert environment["GRAFANA_PG_USER"] == "${GRAFANA_PG_USER:-grafana_ro}"
    assert environment["GRAFANA_PG_PASSWORD"] == "${GRAFANA_PG_PASSWORD:-grafana-ro-dev}"
    assert not {"POSTGRES_USER", "POSTGRES_PASSWORD"} & set(environment)


def test_postgres_creates_the_read_only_role_after_the_schema(compose):
    postgres = compose["services"]["postgres"]
    assert postgres["environment"]["GRAFANA_PG_USER"] == "${GRAFANA_PG_USER:-grafana_ro}"
    assert (
        postgres["environment"]["GRAFANA_PG_PASSWORD"] == "${GRAFANA_PG_PASSWORD:-grafana-ro-dev}"
    )
    scripts = [v.split(":")[1] for v in postgres["volumes"] if f":{INITDB}" in v]
    assert scripts == [f"{INITDB}init.sql", f"{INITDB}zz-grafana-readonly.sh"]
    assert f"./db/zz-grafana-readonly.sh:{INITDB}zz-grafana-readonly.sh:ro" in postgres["volumes"]
    # The image runs init scripts in name order under the en_US.utf8 locale, which ignores
    # punctuation at first level: the role script must sort after init.sql either way.
    names = [Path(script).name for script in scripts]
    assert sorted(names) == names
    assert sorted(names, key=lambda n: re.sub(r"[^a-z0-9]", "", n)) == names


def test_read_only_script_is_executable():
    # Executable *.sh init scripts are run; non-executable ones are sourced by the entrypoint.
    assert READONLY_SCRIPT.stat().st_mode & 0o111


def test_read_only_script_grants_select_only():
    sql = " ".join(READONLY_SCRIPT.read_text().split())
    for statement in [
        'CREATE ROLE :"ro_user" LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT',
        'GRANT CONNECT ON DATABASE :"db" TO :"ro_user"',
        'GRANT USAGE ON SCHEMA public TO :"ro_user"',
        'GRANT SELECT ON ALL TABLES IN SCHEMA public TO :"ro_user"',
        'ALTER DEFAULT PRIVILEGES FOR ROLE :"owner" IN SCHEMA public GRANT SELECT ON TABLES TO :"ro_user"',
        "REVOKE CONNECT ON DATABASE mlflow FROM PUBLIC",
        # No temporary tables for the read-only role (PUBLIC has TEMPORARY by default).
        'REVOKE TEMPORARY ON DATABASE :"db" FROM PUBLIC',
    ]:
        assert statement in sql, statement
    for forbidden in ("INSERT", "UPDATE", "DELETE", "ALL PRIVILEGES", "CREATE ON"):
        assert f"GRANT {forbidden}" not in sql.upper(), forbidden
