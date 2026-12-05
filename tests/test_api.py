"""Model API tests: scoring, the 422 contract, readiness, hot swap and metrics.

Each test gets its own SQLite MLflow registry and its own SQLite API database; the models are
registered directly (no Prefect flow), each run tagged with the ``code_digest`` the API checks.
"""

import decimal
import json
import shutil
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa
from api_contract import ERROR_CODES
from api_payloads import (
    VALID,
    drop_line_field,
    only_debits,
    single_line,
    unbalanced,
    with_account,
    with_amount,
    with_fields,
)
from constant_model import ConstantModel
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from jerisk.api import db
from jerisk.api.main import create_app
from jerisk.api.schemas import API_ERROR_CODES, band_for
from jerisk.data.schema import TRAINING_COLUMNS
from jerisk.data.split import holdout_split, split_by_year
from jerisk.registry import PACKAGE_DIR, PRODUCTION_ALIAS, REGISTERED_MODEL, code_digest
from jerisk.training.risk_model import fit_risk_model

READY_TIMEOUT_S = 60


@pytest.fixture(scope="module")
def rt_model(sample_ledger):
    train, _holdout, _ = holdout_split(split_by_year(sample_ledger)[0])
    return fit_risk_model(train, "lgbm", "RT", {"n_estimators": 50}, seed=42)


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """Fresh SQLite tracking store and model registry for one test."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.chdir(tmp_path)  # the default artifact root lands under tmp_path
    mlflow.set_experiment("api-tests")
    return tmp_path


DIGEST = object()  # sentinel: tag the run with the running code's digest


def register(model, digest=DIGEST, promote: bool = True) -> str:
    """Log ``model`` in a new run, register it and (by default) point ``production`` at it."""
    with mlflow.start_run():
        if digest is DIGEST:
            mlflow.set_tag("code_digest", code_digest(PACKAGE_DIR))
        elif digest is not None:
            mlflow.set_tag("code_digest", digest)
        info = mlflow.pyfunc.log_model(
            name="model", python_model=model, pip_requirements=["mlflow==3.18.0"]
        )
    version = str(mlflow.register_model(info.model_uri, REGISTERED_MODEL).version)
    if promote:
        mlflow.MlflowClient().set_registered_model_alias(
            REGISTERED_MODEL, PRODUCTION_ALIAS, version
        )
    return version


@pytest.fixture
def database_url(tmp_path):
    url = f"sqlite:///{tmp_path}/api.db"
    engine = sa.create_engine(url)
    db.create_schema(engine)
    engine.dispose()
    return url


def wait_until(predicate, timeout_s: float = READY_TIMEOUT_S) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(0.1)


def is_ready(client: TestClient) -> bool:
    return client.get("/health").json()["status"] == "ready"


@pytest.fixture
def make_client(database_url):
    clients = []

    def make(refresh_seconds: int = 60, wait_ready: bool = True) -> TestClient:
        client = TestClient(create_app(database_url=database_url, refresh_seconds=refresh_seconds))
        client.__enter__()
        clients.append(client)
        if wait_ready:
            wait_until(lambda: is_ready(client))
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def client(registry, rt_model, make_client):
    register(rt_model)
    return make_client()


@pytest.fixture
def client_no_model(registry, make_client):
    return make_client(wait_ready=False)


@pytest.fixture
def client_refresh_1s(registry, rt_model, make_client):
    register(rt_model)
    return make_client(refresh_seconds=1)


@pytest.fixture
def promote_constant_model(registry):
    def promote(score: float) -> str:
        return register(ConstantModel(score))

    return promote


@pytest.fixture
def break_registry(registry):
    """Promote a version 2 whose model files are gone, so loading it fails."""

    def breaker() -> str:
        version = register(ConstantModel(0.5))
        location = mlflow.MlflowClient().get_model_version_download_uri(REGISTERED_MODEL, version)
        model_dir = Path(location.removeprefix("file://"))
        assert (model_dir / "MLmodel").is_file()
        shutil.rmtree(model_dir)
        return version

    return breaker


def metric_value(client: TestClient, name: str) -> float:
    total = 0.0
    for family in text_string_to_metric_families(client.get("/metrics").text):
        for sample in family.samples:
            if sample.name == name:
                total += sample.value
    return total


def rows(database_url: str, table: str, posting_id: str) -> list:
    engine = sa.create_engine(database_url)
    try:
        with engine.connect() as conn:
            t = db.metadata.tables[table]
            return list(conn.execute(sa.select(t).where(t.c.posting_id == posting_id)).mappings())
    finally:
        engine.dispose()


# --- tests from the Task 6 brief ----------------------------------------------------------


def test_score_valid_entry(client):
    r = client.post("/score", json=VALID)
    body = r.json()
    assert r.status_code == 200 and 0 <= body["score"] <= 1
    assert "contributions" not in body
    assert "user_factors_withheld" not in body


def test_score_returns_positive_contributions(client):
    body = client.post("/score?explain=true", json=VALID).json()
    contributions = body["contributions"]
    assert isinstance(contributions, list) and len(contributions) <= 3
    assert type(body["user_factors_withheld"]) is bool
    values = [c["contribution"] for c in contributions]
    assert all(v > 0 for v in values) and values == sorted(values, reverse=True)
    assert all(
        set(c) == {"feature", "label", "indicator", "value", "contribution"} for c in contributions
    )
    assert all(c["label"] for c in contributions)


def test_contributions_are_not_stored(client, database_url):
    client.post("/score?explain=true", json=VALID)
    engine = sa.create_engine(database_url)
    with engine.connect() as conn:
        columns = [
            column["name"]
            for table in sa.inspect(conn).get_table_names()
            for column in sa.inspect(conn).get_columns(table)
        ]
    engine.dispose()
    assert not any("contribution" in name for name in columns)


def test_incapable_package_keeps_previous_version(registry, rt_model, monkeypatch):
    from jerisk.api.model_holder import ModelHolder

    previous = register(rt_model)
    holder = ModelHolder(60)
    assert holder.refresh()
    register(ConstantModel(0.5))
    monkeypatch.setattr(ConstantModel, "explain_features", None)
    assert not holder.refresh()
    assert holder.version == previous


def test_incapable_package_is_downloaded_and_counted_once(registry, rt_model, monkeypatch):
    from prometheus_client import CollectorRegistry

    from jerisk.api.model_holder import ModelHolder

    previous = register(rt_model)
    holder = ModelHolder(60, registry=CollectorRegistry())
    assert holder.refresh()
    register(ConstantModel(0.5))
    monkeypatch.setattr(ConstantModel, "explain_features", None)
    original_load = mlflow.pyfunc.load_model
    loads = 0

    def counted_load(*args, **kwargs):
        nonlocal loads
        loads += 1
        return original_load(*args, **kwargs)

    monkeypatch.setattr(mlflow.pyfunc, "load_model", counted_load)
    assert not holder.refresh()
    assert not holder.refresh()
    assert loads == 1
    assert holder.refresh_failures._value.get() == 1
    assert holder.version == previous


def test_score_form_uses_reloaded_model(client):
    import httpx
    from test_frontend import VALID_FORM, make_app, post_form

    answers = []

    def forward(request):
        response = client.request(request.method, str(request.url), content=request.content)
        if request.url.path == "/score":
            assert request.url.params["explain"] == "true"
            answers.append(response.json())
        return httpx.Response(response.status_code, json=response.json())

    page = post_form(make_app(forward), VALID_FORM)
    assert page.status_code == 200
    assert len(answers) == 1
    body = answers[0]
    assert body["contributions"]
    assert "Selected upward factors" in page.text
    assert f"Model version {body['model_version']}" in page.text
    for factor in body["contributions"]:
        assert factor["label"] in page.text
        assert str(factor["contribution"]) not in page.text


def test_training_user_identity_is_withheld_through_score_page(client, rt_model, monkeypatch):
    import httpx
    from lightgbm import LGBMClassifier
    from test_frontend import make_app, make_form, post_form

    original_predict = LGBMClassifier.predict

    def controlled_predict(estimator, features, *args, **kwargs):
        if not kwargs.get("pred_contrib"):
            return original_predict(estimator, features, *args, **kwargs)
        raw = np.zeros((len(features), len(features.columns) + 1))
        private_feature = next(
            column
            for column in features.columns
            if column.startswith("user_")
            and column != "user_unknown"
            and features.iloc[0][column] == 1
        )
        raw[:, features.columns.get_loc(private_feature)] = 100
        raw[:, features.columns.get_loc("n_lines")] = 1
        return raw

    monkeypatch.setattr(LGBMClassifier, "predict", controlled_predict)
    body = client.post("/score?explain=true", json=VALID).json()
    assert body["user_factors_withheld"] is True
    public_factors = json.dumps(body["contributions"])
    assert all(name not in public_factors for name in rt_model.reference.users)
    assert not any(
        item["feature"].startswith("user_") and item["feature"] != "user_unknown"
        for item in body["contributions"]
    )

    def forward(request):
        response = client.request(request.method, str(request.url), content=request.content)
        return httpx.Response(response.status_code, json=response.json())

    form = make_form(
        ("3400", "100.00", "D", "0"),
        ("1600", "100.00", "C", "0"),
        posting_id="t-page",
        posting_date="2024-03-05",
        document_date="2024-03-05",
        entered_date="2024-03-05T10:00",
        user="David",
    )
    page = post_form(make_app(forward), form)
    result = page.text.split('<section class="result"', 1)[1].split("</section>", 1)[0]
    assert "Factors specific to the entry's user are not shown." in result
    assert all(name not in result for name in rt_model.reference.users)


def test_contributions_are_null_for_an_isolation_forest(registry, make_client, sample_ledger):
    train, _holdout, _ = holdout_split(split_by_year(sample_ledger)[0])
    register(fit_risk_model(train, "iforest", "RT", {}, seed=42))
    body = make_client().post("/score?explain=true", json=VALID).json()
    assert 0 <= body["score"] <= 1 and body["contributions"] is None
    assert "user_factors_withheld" not in body


def test_an_explain_failure_is_not_swallowed(client, monkeypatch, database_url):
    def boom(self, lines, top=3):
        raise RuntimeError("explain broke")

    monkeypatch.setattr("jerisk.training.risk_model.RiskModel.explain_features", boom)
    assert "contributions" not in client.post("/score", json=VALID).json()
    with pytest.raises(RuntimeError, match="explain broke"):
        client.post("/score?explain=true", json=VALID)
    engine = sa.create_engine(database_url)
    with engine.connect() as conn:
        assert conn.scalar(sa.select(sa.func.count()).select_from(db.predictions)) == 1
    engine.dispose()


def test_invalid_explanation_option(client_no_model):
    response = client_no_model.post("/score?explain=maybe", json=VALID)
    assert response.status_code == 422
    issue = response.json()["errors"][0]
    assert (issue["code"], issue["field"]) == ("field_invalid", "explain")


def test_posting_id_generated_when_omitted(client):
    body = {k: v for k, v in VALID.items() if k != "posting_id"}
    assert client.post("/score", json=body).json()["posting_id"].startswith("api-")


@pytest.mark.parametrize(
    "payload,field",
    [
        (with_amount(VALID, -5), "amount"),
        (with_amount(VALID, 0), "amount"),
        (with_amount(VALID, 20_000_000), "amount"),
        (with_amount(VALID, "abc"), "amount"),
        (drop_line_field(VALID, "cd_flag"), "cd_flag"),
        (drop_line_field(VALID, "gl_account"), "gl_account"),
        (single_line(VALID), "lines"),
        (only_debits(VALID), "credit"),
        (unbalanced(VALID), "balance"),
    ],
)
def test_bad_input_422(client, payload, field):  # Review Focus 2
    r = client.post("/score", json=payload)
    assert r.status_code == 422 and field in r.text


def test_unknown_user_and_account_still_scored(client):  # Review Focus 1
    assert (
        client.post("/score", json=with_account({**VALID, "user": "Zoe"}, 9999)).status_code == 200
    )


def test_not_ready_without_model(client_no_model):
    assert client_no_model.get("/health").json()["status"] == "not_ready"
    assert client_no_model.post("/score", json=VALID).status_code == 503


def test_hot_swap_by_timer(client_refresh_1s, promote_constant_model):  # Review Focus 3
    promote_constant_model(score=0.99)
    time.sleep(2.5)
    r = client_refresh_1s.post("/score", json=VALID).json()
    assert r["model_version"] == "2" and r["score"] == 0.99


def test_refresh_failure_keeps_previous(client_refresh_1s, break_registry):
    break_registry()
    time.sleep(2.5)
    assert client_refresh_1s.post("/score", json=VALID).json()["model_version"] == "1"
    assert metric_value(client_refresh_1s, "api_model_refresh_failures_total") >= 1


def test_metrics_exposed(client):
    client.post("/score", json=VALID)
    assert "api_requests_total" in client.get("/metrics").text


# --- 422 contract -------------------------------------------------------------------------

# (payload, code, field): one row per contract code, each written out literally.
CONTRACT_CASES = [
    (with_amount(VALID, -5), "amount_not_positive", "lines.0.amount"),
    (with_amount(VALID, 0), "amount_not_positive", "lines.0.amount"),
    (with_amount(VALID, 20_000_000), "amount_too_large", "lines.0.amount"),
    (with_amount(VALID, "abc"), "amount_not_numeric", "lines.0.amount"),
    (with_amount(VALID, True), "amount_not_numeric", "lines.0.amount"),
    (with_amount(VALID, 1.234), "amount_too_precise", "lines.0.amount"),
    (drop_line_field(VALID, "cd_flag"), "line_field_missing", "lines.0.cd_flag"),
    (drop_line_field(VALID, "gl_account"), "line_field_missing", "lines.0.gl_account"),
    (drop_line_field(VALID, "amount"), "line_field_missing", "lines.0.amount"),
    (drop_line_field(VALID, "tax_rate"), "line_field_missing", "lines.0.tax_rate"),
    (single_line(VALID), "too_few_lines", "lines"),
    (with_fields(VALID, lines=[]), "too_few_lines", "lines"),
    (only_debits(VALID), "entry_one_sided", "lines"),
    (unbalanced(VALID), "entry_unbalanced", "lines"),
    (with_account(VALID, 10**12), "field_invalid", "lines.0.gl_account"),
    (with_account(VALID, "abc"), "field_invalid", "lines.0.gl_account"),
    (with_account(VALID, True), "field_invalid", "lines.0.gl_account"),
    (with_fields(VALID, posting_date="2024-02-30"), "field_invalid", "posting_date"),
    (with_fields(VALID, entered_date="2024-03-05T10:00:00+01:00"), "field_invalid", "entered_date"),
    (with_fields(VALID, posting_id="  "), "field_invalid", "posting_id"),
    # Task 1b serving rules (validate_ledger, mode="serving"), mapped at the API's site:
    (
        with_fields(VALID, posting_date="2026-03-05", document_date="2026-03-05"),
        "field_invalid",
        "posting_date",
    ),
]


@pytest.mark.parametrize(("payload", "code", "field"), CONTRACT_CASES)
def test_422_body_follows_the_contract(client, payload, code, field):
    r = client.post("/score", json=payload)
    assert r.status_code == 422
    errors = r.json()["errors"]
    assert set(r.json()) == {"errors"}
    assert all(set(e) == {"code", "field", "message"} for e in errors)
    assert all(e["message"] for e in errors)
    assert {"code": code, "field": field} in [
        {"code": e["code"], "field": e["field"]} for e in errors
    ]


def test_api_error_codes_equal_the_frontend_contract():
    assert API_ERROR_CODES == ERROR_CODES
    # period_empty is /sample's code: its case is in tests/test_working_paper.py.
    assert {code for _, code, _ in CONTRACT_CASES} == set(ERROR_CODES) - {"period_empty"}


def test_one_cent_difference_is_balanced(client):
    payload = with_amount(VALID, 100.0)
    payload["lines"][1]["amount"] = 100.01
    assert client.post("/score", json=payload).status_code == 200


def test_validation_does_not_depend_on_a_model(client_no_model):
    assert client_no_model.post("/score", json=single_line(VALID)).status_code == 422


# --- storage ------------------------------------------------------------------------------


def test_entry_and_prediction_are_stored(client, database_url):
    body = client.post("/score", json=VALID).json()
    (entry,) = rows(database_url, "scored_entries", "t-1")
    (prediction,) = rows(database_url, "predictions", "t-1")
    assert prediction["model_version"] == body["model_version"] == "1"
    assert prediction["score"] == body["score"]
    assert prediction["latency_ms"] >= 0
    header_fields = set(entry["header"])
    line_fields = set().union(*(set(line) for line in entry["lines"]))
    assert header_fields | line_fields == set(TRAINING_COLUMNS)
    assert not header_fields & line_fields
    assert entry["header"]["entered_date"] == "2024-03-05T10:00:00"
    assert [line["amount"] for line in entry["lines"]] == [100.0, 100.0]


def test_rescoring_the_same_entry_adds_a_prediction(client, database_url):
    first = client.post("/score", json=VALID)
    again = client.post("/score", json=VALID)
    assert first.status_code == again.status_code == 200
    assert len(rows(database_url, "scored_entries", "t-1")) == 1
    assert len(rows(database_url, "predictions", "t-1")) == 2


@pytest.mark.parametrize(
    "changed",
    [
        with_fields(VALID, text="changed"),
        with_amount(VALID, 250.0),
        with_account(VALID, 4930),
        with_fields(VALID, entered_date="2024-03-05T23:30:00"),
    ],
    ids=["text", "amount", "account", "entered_date"],
)
def test_a_different_entry_under_a_stored_posting_id_is_a_409(client, database_url, changed):
    client.post("/score", json=VALID)
    r = client.post("/score", json=changed)
    assert r.status_code == 409
    assert r.json() == {
        "errors": [
            {
                "code": "posting_id_conflict",
                "field": "posting_id",
                "message": r.json()["errors"][0]["message"],
            }
        ]
    }
    assert r.json()["errors"][0]["message"]
    (entry,) = rows(database_url, "scored_entries", "t-1")
    assert entry["header"]["text"] == "Rake"
    assert len(rows(database_url, "predictions", "t-1")) == 1


def test_posting_id_conflict_is_not_a_422_contract_code():
    # 409 answers sit outside the frontend's 422 contract (ERROR_CODES).
    assert "posting_id_conflict" not in API_ERROR_CODES


@pytest.mark.parametrize(
    ("amount", "code"),
    [
        (1e30, "amount_too_large"),
        ("1e30", "amount_too_large"),
        ("Infinity", "amount_not_numeric"),
        ("-Infinity", "amount_not_numeric"),
        ("NaN", "amount_not_numeric"),
        ("sNaN", "amount_not_numeric"),
        ("1e-1000000", "amount_not_positive"),
        ("1e1000000", "amount_too_large"),
        (-0.0, "amount_not_positive"),
        ("-0", "amount_not_positive"),
        ("10000000.001", "amount_too_large"),
        ("0.001", "amount_not_positive"),
    ],
)
def test_exotic_amounts_are_422_not_500(client, amount, code):
    r = client.post("/score", json=with_amount(VALID, amount))
    assert r.status_code == 422
    assert {"code": code, "field": "lines.0.amount"} in [
        {"code": e["code"], "field": e["field"]} for e in r.json()["errors"]
    ]


@pytest.mark.parametrize("amount", ["1E+2", 1e2, "100.00", "1.00E+2"])
def test_amount_with_an_exponent_is_valid(client, database_url, amount):
    assert client.post("/score", json=with_amount(VALID, amount)).status_code == 200
    (entry,) = rows(database_url, "scored_entries", "t-1")
    assert [line["amount"] for line in entry["lines"]] == [100.0, 100.0]


def test_rejected_entry_is_not_stored(client, database_url):
    client.post("/score", json=unbalanced(VALID))
    assert rows(database_url, "scored_entries", "t-1") == []
    assert rows(database_url, "predictions", "t-1") == []


# --- readiness, bands, model identity -----------------------------------------------------


def test_health_reports_the_served_version(client):
    assert client.get("/health").json() == {"status": "ready", "model_version": "1"}


def test_health_without_model_has_no_version(client_no_model):
    assert client_no_model.get("/health").json() == {"status": "not_ready", "model_version": None}


def test_first_promotion_makes_the_api_ready(registry, rt_model, make_client):
    client = make_client(refresh_seconds=1, wait_ready=False)
    assert not is_ready(client)
    register(rt_model)
    wait_until(lambda: is_ready(client), timeout_s=10)
    assert client.post("/score", json=VALID).json()["model_version"] == "1"


@pytest.mark.parametrize(
    ("score", "band"),
    [
        (0.0, "low"),
        (0.2999, "low"),
        (0.3, "review"),
        (0.6999, "review"),
        (0.7, "high"),
        (1, "high"),
    ],
)
def test_bands(score, band):
    assert band_for(score) == band


def test_score_band_matches_score(client_refresh_1s, promote_constant_model):
    promote_constant_model(score=0.99)
    wait_until(lambda: client_refresh_1s.get("/health").json()["model_version"] == "2", 10)
    assert client_refresh_1s.post("/score", json=VALID).json()["band"] == "high"


def test_scores_like_the_model_directly(client, rt_model):
    lines = pd.DataFrame(
        [
            {
                "posting_id": "t-1",
                "posting_date": "2024-03-05",
                "document_date": "2024-03-05",
                "entered_date": "2024-03-05T10:00:00",
                "user": "David",
                "text": "Rake",
                **line,
            }
            for line in VALID["lines"]
        ]
    )
    expected = rt_model.predict(None, lines)["score"].iloc[0]
    assert client.post("/score", json=VALID).json()["score"] == pytest.approx(expected)


@pytest.mark.parametrize("digest", ["0" * 64, None], ids=["mismatch", "missing"])
def test_version_built_from_other_code_is_refused(client_refresh_1s, digest):
    """Serving note from Task 4b: the API runs its own jerisk, so the digests must match."""
    register(ConstantModel(0.99), digest=digest)
    time.sleep(2.5)
    assert client_refresh_1s.post("/score", json=VALID).json()["model_version"] == "1"
    assert metric_value(client_refresh_1s, "api_model_refresh_failures_total") >= 1


def test_mismatched_first_version_stays_not_ready(registry, rt_model, make_client):
    register(rt_model, digest="0" * 64)
    client = make_client(refresh_seconds=1, wait_ready=False)
    wait_until(lambda: metric_value(client, "api_model_refresh_failures_total") >= 1, 10)
    assert client.get("/health").json()["status"] == "not_ready"
    assert client.post("/score", json=VALID).status_code == 503


def test_matching_digest_is_accepted(client):
    run_id = mlflow.MlflowClient().get_model_version(REGISTERED_MODEL, "1").run_id
    tag = mlflow.MlflowClient().get_run(run_id).data.tags["code_digest"]
    assert tag == code_digest(PACKAGE_DIR)
    assert client.get("/health").json()["model_version"] == "1"


def test_request_metrics_by_endpoint_and_status(client):
    client.post("/score", json=VALID)
    client.post("/score", json=single_line(VALID))
    text = client.get("/metrics").text
    assert 'api_requests_total{endpoint="/score",status="200"}' in text
    assert 'api_requests_total{endpoint="/score",status="422"}' in text
    assert "api_request_latency_seconds_bucket" in text
    assert "api_errors_total" in text


def test_server_errors_are_counted(client, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("database down")

    monkeypatch.setattr(db, "store_scoring", fail)
    before = metric_value(client, "api_errors_total")
    with pytest.raises(RuntimeError):
        client.post("/score", json=VALID)
    assert metric_value(client, "api_errors_total") == before + 1


# --- review fixes: date field precision, malformed JSON, stuck refused version -------------


@pytest.mark.parametrize(
    ("dates", "field"),
    [
        ({"posting_date": "2025-01-02", "document_date": "2025-01-02"}, "posting_date"),
        ({"document_date": "2024-03-06", "entered_date": "2024-03-06T10:00:00"}, "document_date"),
        ({"entered_date": "2024-03-04T10:00:00"}, "entered_date"),
    ],
    ids=["out_of_year", "document_after_posting", "entered_before_document"],
)
def test_each_date_rule_reports_its_own_field(client, dates, field):
    r = client.post("/score", json=with_fields(VALID, **dates))
    assert r.status_code == 422
    assert [(e["code"], e["field"]) for e in r.json()["errors"]] == [("field_invalid", field)]


def test_truncated_json_body_is_field_invalid_on_body(client):
    r = client.post(
        "/score",
        content=b'{"posting_id": "t-1", "lines": [',
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 422
    assert [(e["code"], e["field"]) for e in r.json()["errors"]] == [("field_invalid", "body")]


def test_a_refused_version_counts_once(registry, rt_model):
    from prometheus_client import CollectorRegistry

    from jerisk.api.model_holder import ModelHolder

    register(rt_model)
    holder = ModelHolder(refresh_seconds=60, registry=CollectorRegistry())
    assert holder.refresh() and holder.version == "1"
    refused = register(ConstantModel(0.99), digest="0" * 64)
    assert not holder.refresh()
    assert not holder.refresh()
    assert holder.refresh_failures._value.get() == 1
    assert holder.version == "1"
    newer = register(ConstantModel(0.5), digest="1" * 64)  # a new alias value is evaluated
    assert newer != refused
    assert not holder.refresh()
    assert holder.refresh_failures._value.get() == 2
    register(ConstantModel(0.42))  # matching digest: served
    assert holder.refresh() and holder.version == "4"


# --- Codex review of PR #14 -----------------------------------------------------------------

JSON = {"content-type": "application/json"}


def body_with_amount_token(token: str) -> bytes:
    """VALID as raw JSON with both amounts written as the literal ``token``."""
    import json

    text = json.dumps(with_amount(VALID, 100.0))
    assert text.count('"amount": 100.0') == 2
    return text.replace('"amount": 100.0', f'"amount": {token}').encode()


@pytest.mark.parametrize(
    ("token", "code"),
    [
        ("10000000.0000000001", "amount_too_large"),
        ("1.00000000000000001", "amount_too_precise"),
        ('"10000000.0000000001"', "amount_too_large"),
        ('"1.00000000000000001"', "amount_too_precise"),
    ],
    ids=["number_large", "number_precise", "string_large", "string_precise"],
)
def test_amounts_are_exact_decimals_in_both_transports(client, token, code):  # finding 1
    r = client.post("/score", content=body_with_amount_token(token), headers=JSON)
    assert r.status_code == 422
    assert (code, "lines.0.amount") in [(e["code"], e["field"]) for e in r.json()["errors"]]


@pytest.mark.parametrize("token", ["100.00", '"100.00"', "100", "1E+2"])
def test_exact_amounts_are_accepted_in_both_transports(client, database_url, token):
    r = client.post("/score", content=body_with_amount_token(token), headers=JSON)
    assert r.status_code == 200
    (entry,) = rows(database_url, "scored_entries", "t-1")
    assert [line["amount"] for line in entry["lines"]] == [100.0, 100.0]


@pytest.mark.parametrize(
    "content",
    [b'{"posting_id": "t-1", "lines": [', b'{"text":"\xff"}', b"\xff\xfe\x00"],
    ids=["truncated", "invalid_utf8", "binary"],
)
def test_malformed_body_uses_the_contract_envelope(client, content):  # finding 6
    r = client.post("/score", content=content, headers=JSON)
    assert r.status_code == 422
    assert r.json() == {
        "errors": [
            {"code": "field_invalid", "field": "body", "message": r.json()["errors"][0]["message"]}
        ]
    }


@pytest.mark.parametrize("content", [b"[]", b'"x"', b"null"], ids=["list", "string", "null"])
def test_non_object_body_is_field_invalid_on_body(client, content):
    r = client.post("/score", content=content, headers=JSON)
    assert r.status_code == 422
    assert [(e["code"], e["field"]) for e in r.json()["errors"]] == [("field_invalid", "body")]


def test_identical_resend_with_negative_zero_is_not_a_conflict(client, database_url):  # finding 3
    payload = drop_line_field(VALID, "tax_rate")
    payload["lines"][0]["tax_rate"] = -0.0
    assert [client.post("/score", json=payload).status_code for _ in range(2)] == [200, 200]
    assert len(rows(database_url, "scored_entries", "t-1")) == 1
    assert len(rows(database_url, "predictions", "t-1")) == 2


def test_rollback_during_load_discards_the_withdrawn_candidate(registry, rt_model, monkeypatch):
    """Finding 2: production moves to v2, then back to v1 while v2's files download."""
    from prometheus_client import CollectorRegistry

    from jerisk.api import model_holder

    register(rt_model)
    holder = model_holder.ModelHolder(refresh_seconds=60, registry=CollectorRegistry())
    assert holder.refresh() and holder.version == "1"
    register(ConstantModel(0.99))  # v2 promoted
    real_load = model_holder.mlflow.pyfunc.load_model
    loads = []

    def load_then_roll_back(uri):
        loads.append(uri)
        model = real_load(uri)
        mlflow.MlflowClient().set_registered_model_alias(REGISTERED_MODEL, PRODUCTION_ALIAS, "1")
        return model

    monkeypatch.setattr(model_holder.mlflow.pyfunc, "load_model", load_then_roll_back)
    assert not holder.refresh()
    assert loads == [f"models:/{REGISTERED_MODEL}/2"]
    assert holder.version == "1"
    assert holder.refresh_failures._value.get() == 0  # superseded, not a failure
    assert holder.refresh() and holder.version == "1"
    assert loads == [f"models:/{REGISTERED_MODEL}/2"]  # v1 still served, nothing reloaded


def test_openapi_documents_the_score_request_body(client):
    body = client.get("/openapi.json").json()["paths"]["/score"]["post"]["requestBody"]
    schema = body["content"]["application/json"]["schema"]
    assert {"posting_date", "lines"} <= set(schema["properties"])
    assert "gl_account" in schema["properties"]["lines"]["items"]["properties"]
    assert "$ref" not in str(schema)
    responses = client.get("/openapi.json").json()["paths"]["/score"]["post"]["responses"]
    assert {"200", "409", "422", "503"} <= set(responses)
    errors = responses["422"]["content"]["application/json"]["schema"]["properties"]["errors"]
    assert set(errors["items"]["required"]) == {"code", "field", "message"}


@pytest.mark.parametrize(
    "token",
    [
        f"1e{decimal.MAX_EMAX + 1}",  # beyond Decimal's exponent range
        "9" * 5000,  # beyond Python's int-parsing digit limit
    ],
)
def test_out_of_range_number_tokens_answer_like_their_quoted_form(client, token):
    """Codex re-review of #14: an unquoted amount must get the same contract answer as quoted."""
    template = json.dumps(with_amount(VALID, "AMOUNT"))
    unquoted = client.post(
        "/score",
        content=template.replace('"AMOUNT"', token),
        headers={"content-type": "application/json"},
    )
    quoted = client.post("/score", json=with_amount(VALID, token))
    assert unquoted.status_code == quoted.status_code == 422
    assert unquoted.json() == quoted.json()


@pytest.mark.parametrize("field", ["posting_id", "user"])
@pytest.mark.parametrize("token", [f"1e{decimal.MAX_EMAX + 1}", "9" * 5000, "900"])
def test_unquoted_numbers_are_never_accepted_as_identifiers(client, field, token):
    """Codex re-review 2 of #14: an unquoted number must not become a string identifier."""
    template = json.dumps({**VALID, field: "PLACEHOLDER"})
    r = client.post(
        "/score",
        content=template.replace('"PLACEHOLDER"', token),
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 422
    assert [(e["code"], e["field"]) for e in r.json()["errors"]] == [("field_invalid", field)]


def test_huge_integer_account_is_rejected_without_int_conversion(client, monkeypatch):
    """Security review of 2ba82d1: a huge unquoted integer never reaches int() as a number."""
    template = json.dumps(with_account(VALID, "PLACEHOLDER"))
    started = time.monotonic()
    r = client.post(
        "/score",
        content=template.replace('"PLACEHOLDER"', "9" * 1_000_000),
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 422
    assert [e["field"] for e in r.json()["errors"]] == ["lines.0.gl_account"]
    assert time.monotonic() - started < 5


def _put(payload: dict, field: str, value) -> dict:
    out = json.loads(json.dumps(payload))
    if field in ("gl_account", "amount", "tax_rate"):
        for line in out["lines"]:
            line[field] = value
    else:
        out[field] = value
    return out


@pytest.mark.parametrize("field", ["amount", "tax_rate", "gl_account"])
@pytest.mark.parametrize(
    "token",
    [
        f"1e{decimal.MAX_EMAX + 1}",
        f"0e{decimal.MAX_EMAX + 1}",
        f"-1e{decimal.MAX_EMAX + 1}",
        "9" * 5000,
    ],
)
def test_numeric_fields_answer_unquoted_tokens_like_quoted(client, field, token):
    """Codex re-review 3 of #14: same answer for a number token unquoted and quoted."""
    template = json.dumps(_put(VALID, field, "PLACEHOLDER"))
    unquoted = client.post(
        "/score",
        content=template.replace('"PLACEHOLDER"', token),
        headers={"content-type": "application/json"},
    )
    quoted = client.post("/score", json=_put(VALID, field, token))
    assert unquoted.status_code == quoted.status_code
    if quoted.status_code == 422:  # the contract identity is (code, field); messages are text

        def identity(response):
            return [(e["code"], e["field"]) for e in response.json()["errors"]]

        assert identity(unquoted) == identity(quoted)


@pytest.mark.parametrize("field", ["posting_date", "document_date", "entered_date"])
@pytest.mark.parametrize("token", ["0", "1700000000", f"0e{decimal.MAX_EMAX + 1}", "2024.0331"])
def test_dates_reject_unquoted_numbers(client, field, token):
    """Codex re-review 4 of #14: a JSON number is never read as a Unix time for a date."""
    template = json.dumps({**VALID, field: "PLACEHOLDER"})
    r = client.post(
        "/score",
        content=template.replace('"PLACEHOLDER"', token),
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 422
    assert [(e["code"], e["field"]) for e in r.json()["errors"]] == [("field_invalid", field)]


@pytest.mark.parametrize("token", ["3.4e3", "3400.0", "3.4E+3"])
def test_account_rejects_decimal_numbers_like_their_quoted_form(client, token):
    """Codex re-review 4 of #14: unquoted 3.4e3 was accepted as 3400 while "3.4e3" was not."""
    template = json.dumps(with_account(VALID, "PLACEHOLDER"))
    unquoted = client.post(
        "/score",
        content=template.replace('"PLACEHOLDER"', token),
        headers={"content-type": "application/json"},
    )
    quoted = client.post("/score", json=with_account(VALID, token))
    assert unquoted.status_code == quoted.status_code == 422
    assert [(e["code"], e["field"]) for e in unquoted.json()["errors"]] == [
        ("field_invalid", "lines.0.gl_account")
    ]


def test_integer_accounts_in_both_forms_are_still_scored(client):
    assert client.post("/score", json=with_account(VALID, 3400)).status_code == 200
    assert client.post("/score", json=with_account(VALID, "3400")).status_code == 200


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("document_date", "0"),
        ("posting_date", "1700000000"),
        ("posting_date", " 2024-03-05"),
        ("posting_date", "2024-03-05T00:00:00"),
        ("entered_date", "0"),
        ("entered_date", "2024-03-05"),
        ("entered_date", "2024-03-05T10:00:00+00:00"),
        ("entered_date", "2024-03-05T10:00:00Z"),
    ],
)
def test_dates_must_be_literal_iso_strings(client, field, value):
    """Codex re-review 5 of #14: "0" was read as a Unix time and stored as 1970-01-01."""
    r = client.post("/score", json={**VALID, field: value})
    assert r.status_code == 422
    assert [(e["code"], e["field"]) for e in r.json()["errors"]] == [("field_invalid", field)]


@pytest.mark.parametrize(
    "value",
    [
        "2024-03-05T10:00",
        "2024-03-05T10:00:00",
        "2024-03-05 10:00:00",
        "2024-03-05T10:00:00.250000",
    ],
)
def test_iso_entered_dates_are_accepted(client, value):
    assert client.post("/score", json={**VALID, "entered_date": value}).status_code == 200


@pytest.mark.parametrize("value", [" 3400 ", "3400 ", "+3400", "３４００"])
def test_account_strings_are_ascii_digits_only(client, value):
    """Codex re-review 5 of #14: a padded account was accepted and stored as 3400."""
    r = client.post("/score", json=with_account(VALID, value))
    assert r.status_code == 422
    assert [(e["code"], e["field"]) for e in r.json()["errors"]] == [
        ("field_invalid", "lines.0.gl_account")
    ]


# --- /score outcome counter: series exist before the first request (PR #23 review, finding 1) --

SCORE_OUTCOME = "api_score_outcomes_total"


def score_samples(client: TestClient) -> dict[tuple[str, tuple], float]:
    samples = {}
    for family in text_string_to_metric_families(client.get("/metrics").text):
        for sample in family.samples:
            samples[(sample.name, tuple(sorted(sample.labels.items())))] = sample.value
    return samples


def test_score_telemetry_exists_before_any_score_request(tmp_path):
    # No lifespan: the model holder never contacts MLflow; no /score request is made.
    app = create_app(database_url=f"sqlite:///{tmp_path / 'api.db'}", refresh_seconds=3600)
    samples = score_samples(TestClient(app))
    # Both outcome children at 0, so a first burst of errors is an increase Prometheus can see.
    assert samples[(SCORE_OUTCOME, (("outcome", "success"),))] == 0
    assert samples[(SCORE_OUTCOME, (("outcome", "error"),))] == 0
    # The /score latency histogram child exists too (count 0, every bucket 0).
    count = ("api_request_latency_seconds_count", (("endpoint", "/score"),))
    assert samples[count] == 0


def test_score_outcomes_count_server_errors_apart(client, monkeypatch):
    before = score_samples(client)
    success = (SCORE_OUTCOME, (("outcome", "success"),))
    error = (SCORE_OUTCOME, (("outcome", "error"),))
    assert client.post("/score", json=VALID).status_code == 200
    assert client.post("/score", json=single_line(VALID)).status_code == 422
    client.get("/health")  # not /score: not an outcome

    def fail(*args, **kwargs):
        raise RuntimeError("database down")

    monkeypatch.setattr(db, "store_scoring", fail)
    with pytest.raises(RuntimeError):
        client.post("/score", json=VALID)
    after = score_samples(client)
    # error = a 5xx response; every other /score response (422 included) is not an error.
    assert after[success] == before[success] + 2
    assert after[error] == before[error] + 1


def test_feedback_history_and_latest_decision_rate(client, database_url):
    query = sa.text((Path(__file__).resolve().parents[1] / "db/disagreement_rate.sql").read_text())
    engine = sa.create_engine(database_url)
    with engine.connect() as conn:
        assert conn.scalar(query) is None
    for posting_id in ("A", "B"):
        assert client.post("/score", json=with_fields(VALID, posting_id=posting_id)).is_success
    for posting_id, decision, expected in [
        ("A", "overrule", 1),
        ("B", "overrule", 1),
        ("A", "accept", 0.5),
    ]:
        body = {"posting_id": posting_id, "decision": decision, "reason": "Checked invoice"}
        assert client.post("/feedback", json=body).status_code == 201
        with engine.connect() as conn:
            assert conn.scalar(query) == expected
    with engine.connect() as conn:
        assert conn.execute(
            sa.text("SELECT decision, reason FROM overrules ORDER BY id")
        ).all() == [
            ("overrule", "Checked invoice"),
            ("overrule", "Checked invoice"),
            ("accept", "Checked invoice"),
        ]
    engine.dispose()
    metrics = client.get("/metrics").text
    assert 'api_feedback_total{decision="overrule"} 2.0' in metrics
    assert 'api_feedback_total{decision="accept"} 1.0' in metrics


def test_unknown_feedback_id_and_openapi(client_no_model):
    r = client_no_model.post(
        "/feedback", json={"posting_id": "absent", "decision": "accept", "reason": "Checked"}
    )
    assert r.status_code == 404
    import api_contract

    assert (
        r.json()["errors"][0]["code"]
        == api_contract.POSTING_ID_UNKNOWN_CODE
        == "posting_id_unknown"
    )
    assert api_contract.POSTING_ID_UNKNOWN_CODE not in ERROR_CODES
    assert r.json()["errors"][0]["field"] == "posting_id"
    assert 'api_feedback_total{decision="accept"} 0.0' in client_no_model.get("/metrics").text
    spec = client_no_model.get("/openapi.json").json()["paths"]["/feedback"]["post"]
    assert set(spec["requestBody"]["content"]["application/json"]["schema"]["required"]) == {
        "posting_id",
        "decision",
        "reason",
    }
    assert {"201", "404", "422"} <= spec["responses"].keys()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("decision", "approve"),
        ("reason", " \t"),
        ("reason", "a" * 1001),
        ("reason", None),
        ("reason", "\x1b[2J\u202e"),
        ("reason", "memo\u202e"),
        ("reason", "\u200b"),
        ("reason", " \ufe0f"),
        ("reason", "a\x00b"),
        ("posting_id", 123),
        ("posting_id", " "),
    ],
)
def test_invalid_feedback(client_no_model, field, value):
    body = {"posting_id": "A", "decision": "accept", "reason": "Checked", field: value}
    r = client_no_model.post("/feedback", json=body)
    assert r.status_code == 422
    e = r.json()["errors"][0]
    assert (e["code"], e["field"]) == ("field_invalid", field)
    assert e["message"] and e["code"] in ERROR_CODES


@pytest.mark.parametrize(
    ("path", "raw"),
    [
        ("/score", b'{"lines":[{"amount":1,"amount":2}]}'),
        ("/sample", b'{"k":1,"k":2}'),
        ("/feedback", b'{"decision":"accept","decision":"overrule"}'),
    ],
)
def test_duplicate_keys_rejected(client, path, raw):
    response = client.post(path, content=raw)
    assert response.status_code == 422
    assert [(e["code"], e["field"]) for e in response.json()["errors"]] == [
        ("field_invalid", "body")
    ]


def test_swap_between_prediction_and_attribution_keeps_one_model(
    registry, rt_model, database_url, monkeypatch
):
    from jerisk.api.model_holder import ModelHolder
    from jerisk.training.risk_model import RiskModel

    version = register(rt_model)
    holder = ModelHolder(60)
    with TestClient(create_app(database_url=database_url, holder=holder)) as api:
        wait_until(lambda: is_ready(api))
        expected = api.post("/score?explain=true", json=VALID).json()
        replacement = register(ConstantModel(0.77))
        original = RiskModel.explain_features

        def swap_then_explain(model, features):
            assert holder.refresh() and holder.version == replacement
            return original(model, features)

        monkeypatch.setattr(RiskModel, "explain_features", swap_then_explain)
        observed = api.post("/score?explain=true", json=VALID).json()
        assert expected["contributions"] and expected["model_version"] == version
        assert observed == expected
        following = api.post("/score?explain=true", json=VALID).json()
        assert following["model_version"] == replacement
        assert following["score"] == 0.77 and following["contributions"] is None
