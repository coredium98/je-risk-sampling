"""Prometheus, Grafana and alerting provisioning: parsed and checked against the API's metrics.

These tests read the files as committed. They check that every query names a metric the Model
API really exposes, that the ``API degraded`` rule encodes the plan's thresholds (error rate
> 5% over 5 min or p95 > 1 s), that the Prometheus queries are the ones promtool tests
(``prometheus/tests/``), and that the Compose services wire the files in read-only.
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

# The alert measures user traffic: /score only (health probes and scrapes would dilute it). The
# API creates the /score series at 0 on startup: both queries answer 0 when it is idle, and
# nothing (no data) when the series are missing. No "or vector(...)" fallback makes up a value.
ERROR_SHARE_EXPR = (
    'sum(increase(api_score_outcomes_total{outcome="error"}[5m])) '
    "/ clamp_min(sum(increase(api_score_outcomes_total[5m])), 1)"
)
# histogram_quantile answers NaN when /score had no request in the window; ">= 0" drops it and
# the right-hand side answers 0, from the /score +Inf bucket (so nothing if the buckets are missing).
P95_EXPR = (
    "(histogram_quantile(0.95, sum by (le) "
    '(rate(api_request_latency_seconds_bucket{endpoint="/score"}[5m]))) >= 0) '
    'or (sum(rate(api_request_latency_seconds_bucket{endpoint="/score",le="+Inf"}[5m])) * 0)'
)
# 1 when the latest scrape failed, 0 when it succeeded, while Prometheus saw the API up in the
# last day; no data otherwise (never up, down for over a day, no target), which noDataState
# KeepLast turns into "keep the last state".
API_DOWN_EXPR = '(up{job="api"} == bool 0) and (max_over_time(up{job="api"}[1d]) == 1)'
# 1 when there is no api target, or it is up but the /score series are absent; no data otherwise.
TELEMETRY_MISSING_EXPR = (
    'max(absent(up{job="api"}) '
    'or on() (max(up{job="api"}) == 1 '
    'unless on() (count(api_score_outcomes_total{job="api",outcome="success"}) '
    'and on() count(api_score_outcomes_total{job="api",outcome="error"}) '
    'and on() count(api_request_latency_seconds_count{job="api",endpoint="/score"}) '
    'and on() count(api_request_latency_seconds_bucket{job="api",endpoint="/score",le="+Inf"}))))'
)
# Grafana rule title and query refId -> the promtool recording rule mirroring it.
MIRRORED_QUERIES = {
    ("API degraded", "A"): "jrs:score_error_share:5m",
    ("API degraded", "B"): "jrs:score_latency_p95:5m",
    ("API down", "A"): "jrs:api_down",
    ("API telemetry missing", "A"): "jrs:api_telemetry_missing",
}
PROMTOOL_TESTS = ROOT / "prometheus" / "tests"

GRAFANA_IMAGE = "grafana/grafana:13.3.1"
PROMETHEUS_IMAGE = "prom/prometheus:v3.16.0"

# Wording rule (plan Global Constraints): an alert never asserts fraud.
FORBIDDEN_WORDS = re.compile(r"fraud", re.IGNORECASE)


def load_yaml(path: Path):
    return yaml.safe_load(path.read_text())


@pytest.fixture(scope="module")
def exposed_samples(tmp_path_factory) -> set[str]:
    """Sample names on the API's /metrics, after one request (the per-endpoint request series
    exist only then; the /score series the alerts read exist from startup).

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


def test_dashboard_error_rate_is_the_alert_query(dashboard):
    # The panel shows what "API degraded" evaluates: the /score outcome counter, whose error
    # child exists from startup, so a first burst of errors shows up as well.
    [panel] = [p for p in dashboard["panels"] if p["title"] == "Error rate"]
    [target] = panel["targets"]
    assert target["expr"] == ERROR_SHARE_EXPR
    assert target["legendFormat"] == "/score"


def test_dashboard_panel_ids_are_unique(dashboard):
    ids = [panel["id"] for panel in dashboard["panels"]]
    assert len(ids) == len(set(ids))


# --- Alerting ------------------------------------------------------------------------------


def test_api_degraded_rule(rules, exposed_samples):
    rule = rules["API degraded"]
    queries = {query["refId"]: query for query in rule["data"]}
    assert set(queries) == {"A", "B", "C"}
    assert rule["condition"] == "C"

    error_share, p95, condition = queries["A"], queries["B"], queries["C"]
    for query, expr in ((error_share, ERROR_SHARE_EXPR), (p95, P95_EXPR)):
        assert query["datasourceUid"] == PROMETHEUS_UID
        assert query["model"]["expr"] == expr
        assert query["model"]["instant"] is True
        assert api_metric_names(expr) <= exposed_samples
        # Missing series give no data: no fallback manufactures a value from nothing.
        assert "vector(" not in expr
    # Error rate above 5% over 5 min, or p95 latency above 1 s.
    assert condition["datasourceUid"] == "__expr__"
    assert condition["model"]["type"] == "math"
    assert condition["model"]["expression"] == "$A > 0.05 || $B > 1"
    # A short pending period against flapping. No data (missing telemetry, stopped API) is
    # reported by "API telemetry missing" and "API down", not by this rule.
    assert rule["for"] == "1m"
    assert rule["noDataState"] == "OK"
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
    # No data (never up, or down for over a day): keep the last state, so a first start stays
    # normal and a long outage stays firing (Grafana v13.3.1 accepts "KeepLast",
    # pkg/services/ngalert/models/alert_rule.go NoDataStateFromString).
    assert rule["noDataState"] == "KeepLast"
    assert rule["execErrState"] == "Error"
    assert rule["labels"] == {"severity": "critical"}


def test_api_telemetry_missing_rule(rules, exposed_samples):
    rule = rules["API telemetry missing"]
    queries = {query["refId"]: query for query in rule["data"]}
    assert set(queries) == {"A", "B"}
    assert rule["condition"] == "B"
    missing, condition = queries["A"], queries["B"]
    assert missing["datasourceUid"] == PROMETHEUS_UID
    assert missing["model"]["expr"] == TELEMETRY_MISSING_EXPR
    assert missing["model"]["instant"] is True
    # The series it requires are the ones the API exports from startup.
    assert api_metric_names(TELEMETRY_MISSING_EXPR) <= exposed_samples
    assert condition["model"]["type"] == "math"
    assert condition["model"]["expression"] == "$A == 1"
    assert rule["for"] == "1m"
    # No data is this query's healthy answer.
    assert rule["noDataState"] == "OK"
    assert rule["execErrState"] == "Error"
    # A state of its own, distinct from a confirmed outage ("API down" is critical).
    assert rule["labels"] == {"severity": "warning"}


def test_no_rule_turns_no_data_into_an_alert(rules):
    for title, rule in rules.items():
        assert rule["noDataState"] != "Alerting", title


# --- promtool rule tests mirror the Grafana queries ----------------------------------------


@pytest.fixture(scope="module")
def mirror_rules() -> dict:
    groups = load_yaml(PROMTOOL_TESTS / "rules.yml")["groups"]
    return {
        rule.get("record") or rule["alert"]: rule for group in groups for rule in group["rules"]
    }


@pytest.mark.parametrize(("source", "record"), MIRRORED_QUERIES.items())
def test_promtool_rules_mirror_the_grafana_queries_exactly(rules, mirror_rules, source, record):
    title, ref_id = source
    [query] = [q for q in rules[title]["data"] if q["refId"] == ref_id]
    assert mirror_rules[record]["expr"] == query["model"]["expr"]


def test_every_grafana_prometheus_query_is_mirrored(rules):
    queried = {
        (title, query["refId"])
        for title, rule in rules.items()
        for query in rule["data"]
        if query["datasourceUid"] == PROMETHEUS_UID
    }
    assert queried == set(MIRRORED_QUERIES)


def test_promtool_test_file_loads_the_mirror_rules():
    tests = load_yaml(PROMTOOL_TESTS / "api-alerts.test.yml")
    assert tests["rule_files"] == ["rules.yml"]
    names = {test["name"] for test in tests["tests"]}
    assert {
        "first burst of server errors",
        "idle API with its series",
        "API up without its score series",
        "no api target",
        "API never up",
        "API up then down for 25 hours",
        "API down then up",
    } <= names


def test_ci_runs_the_promtool_tests_with_the_pinned_image():
    steps = load_yaml(ROOT / ".github" / "workflows" / "ci.yml")["jobs"]["unit"]["steps"]
    runs = [step.get("run", "") for step in steps]
    [command] = [run for run in runs if "promtool" in run]
    assert PROMETHEUS_IMAGE in command
    assert "test rules" in command
    assert "api-alerts.test.yml" in command


def test_api_rules_share_the_group_and_the_contact_point():
    groups = load_yaml(PROVISIONING / "alerting" / "alerts.yml")["groups"]
    [group] = [g for g in groups if g["name"] == "api"]
    assert {rule["title"] for rule in group["rules"]} == {
        "API degraded",
        "API down",
        "API telemetry missing",
    }
    for rule in group["rules"]:
        # No per-rule notification settings: the root policy sends everything to alert-sink.
        assert "notification_settings" not in rule


def test_rule_labels_route_to_the_sink(rules):
    rule = rules["API degraded"]
    assert rule["labels"] == {"severity": "warning"}
    assert rule["dashboardUid"] == "je-risk"


def test_population_alert_is_linked_and_uses_the_root_contact_point(rules):
    rule = rules["Possible manipulation — investigate"]
    assert rule["uid"] == "population-drift"
    assert rule["dashboardUid"] == "je-risk-population"
    assert rule["panelId"] == 1
    assert rule["annotations"]["__dashboardUid__"] == rule["dashboardUid"]
    assert rule["annotations"]["__panelId__"] == str(rule["panelId"])
    assert "notification_settings" not in rule
    data, condition = rule["data"]
    assert data["datasourceUid"] == POSTGRES_UID
    assert condition["model"]["expression"] == "$A > 0"
    assert rule["condition"] == condition["refId"]
    assert set(rules) == {
        "API degraded",
        "API down",
        "API telemetry missing",
        "Possible manipulation — investigate",
        "Retraining triggered",
    }


def test_retraining_alert_is_linked_to_the_events_panel(rules):
    rule = rules["Retraining triggered"]
    assert rule["uid"] == "retraining-triggered"
    assert rule["dashboardUid"] == "je-risk-population"
    assert rule["panelId"] == 6
    assert rule["annotations"]["__dashboardUid__"] == rule["dashboardUid"]
    assert rule["annotations"]["__panelId__"] == str(rule["panelId"])
    data, condition = rule["data"]
    assert data["datasourceUid"] == POSTGRES_UID
    assert rule["condition"] == condition["refId"]
    assert condition["model"]["expression"] == "$A > 0"
    sql = data["model"]["rawSql"]
    assert "FROM retraining_events" in sql
    assert "AS triggered" in sql
    assert "state = 'failed'" in sql
    assert "finished_at" in sql
    assert sql.count("interval '10 minutes'") == 2


def test_population_queries_exclude_unknown_except_in_window_status():
    population = json.loads((PROVISIONING / "dashboards" / "population.json").read_text())
    assert population["uid"] == "je-risk-population"
    by_title = {panel["title"]: panel for panel in population["panels"]}
    for title in ("Population drift", "First-digit profile", "Performance on released labels"):
        [target] = by_title[title]["targets"]
        assert target["datasource"]["uid"] == POSTGRES_UID
        assert "p.model_version <> 'unknown'" in target["rawSql"]
        assert "$__timeFilter(p.window_end)" in target["rawSql"]
    [status] = by_title["Window status"]["targets"]
    assert "'unknown'" not in status["rawSql"]
    assert "details->>'reason'" in status["rawSql"]
    assert (
        "new_version IS DISTINCT FROM 'unknown'"
        in by_title["Retraining events"]["targets"][0]["rawSql"]
    )
    feedback = (ROOT / "db" / "disagreement_rate_window.sql").read_text()
    assert (
        by_title["Auditor disagreement"]["targets"][0]["rawSql"]
        == feedback.split("\n", 1)[1].strip()
    )


def test_population_dashboard_shows_the_api_traffic_panels(dashboard):
    population = json.loads((PROVISIONING / "dashboards" / "population.json").read_text())
    ids = [panel["id"] for panel in population["panels"]]
    assert len(ids) == len(set(ids))
    assert population["panels"][0]["type"] == "row"
    assert population["panels"][0]["title"] == "API traffic"
    by_title = {panel["title"]: panel for panel in population["panels"]}
    source = {panel["title"]: panel for panel in dashboard["panels"]}
    for title in ("Request rate", "Latency p50 / p95", "Error rate"):
        panel = by_title[title]
        assert panel["datasource"]["uid"] == PROMETHEUS_UID
        assert [t["expr"] for t in panel["targets"]] == [
            t["expr"] for t in source[title]["targets"]
        ]
        assert panel["fieldConfig"] == source[title]["fieldConfig"]
        assert all(t["datasource"]["uid"] == PROMETHEUS_UID for t in panel["targets"])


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
        *sorted((PROVISIONING / "dashboards").glob("*.json")),
    ]:
        assert not FORBIDDEN_WORDS.search(path.read_text()), path


def test_every_provisioning_file_declares_api_version_1():
    for path in sorted(PROVISIONING.glob("*/*.yml")):
        assert load_yaml(path)["apiVersion"] == 1, path


# --- Compose -------------------------------------------------------------------------------


def test_default_simulator_rate_supports_full_alert_windows(compose):
    assert compose["services"]["simulator"]["environment"]["RATE_PER_SEC"] == "${RATE_PER_SEC:-3}"
    assert "RATE_PER_SEC=3" in (ROOT / ".env.example").read_text().splitlines()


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
# PostgreSQL 16 server-side large-object functions that create, write or delete one (signatures
# from pg_proc in postgres:16). lo_import is already superuser-only; revoking it again is a no-op.
LARGE_OBJECT_WRITERS = (
    "lo_creat(integer), lo_create(oid), lo_from_bytea(oid, bytea), lo_import(text), "
    "lo_import(text, oid), lo_open(oid, integer), lo_put(oid, bigint, bytea), "
    "lowrite(integer, bytea), lo_truncate(integer, integer), lo_truncate64(integer, bigint), "
    "lo_unlink(oid)"
)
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
        "REVOKE CONNECT, TEMPORARY ON DATABASE mlflow FROM PUBLIC",
        # No temporary tables for the read-only role (PUBLIC has TEMPORARY by default).
        'REVOKE TEMPORARY ON DATABASE :"db" FROM PUBLIC',
        # Only the jerisk database: PUBLIC can connect to (and create temporary tables in)
        # the maintenance databases by default.
        "REVOKE CONNECT, TEMPORARY ON DATABASE postgres FROM PUBLIC",
        "REVOKE CONNECT, TEMPORARY ON DATABASE template1 FROM PUBLIC",
        # No large objects: PUBLIC may execute the creation and write functions by default.
        f"REVOKE EXECUTE ON FUNCTION {LARGE_OBJECT_WRITERS} FROM PUBLIC",
    ]:
        assert statement in sql, statement
    for forbidden in ("INSERT", "UPDATE", "DELETE", "ALL PRIVILEGES", "CREATE ON"):
        assert f"GRANT {forbidden}" not in sql.upper(), forbidden
