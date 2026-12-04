"""Test 6: the production API image against Postgres and MLflow (``docker-compose.ci.yml``).

Run with the stack up: ``docker compose -f docker-compose.ci.yml up -d --wait`` then
``pytest -m integration``. The API and Postgres are reached through their mapped ports.
"""

import json
import os
import uuid

import httpx
import pytest
import sqlalchemy as sa
from api_payloads import VALID, single_line, with_fields

pytestmark = pytest.mark.integration

API_URL = f"http://localhost:{os.environ.get('API_PORT', '8000')}"
DATABASE_URL = sa.URL.create(
    "postgresql+psycopg",
    username=os.environ.get("POSTGRES_USER", "jerisk"),
    password=os.environ.get("POSTGRES_PASSWORD", "jerisk-dev"),
    host="localhost",
    port=int(os.environ.get("POSTGRES_PORT", "5432")),
    database="jerisk",
)


@pytest.fixture(scope="module")
def api():
    with httpx.Client(base_url=API_URL, timeout=30) as client:
        yield client


@pytest.fixture(scope="module")
def conn():
    engine = sa.create_engine(DATABASE_URL)
    with engine.connect() as connection:
        yield connection
    engine.dispose()


def test_health_serves_version_1(api):
    assert api.get("/health").json() == {"status": "ready", "model_version": "1"}


def test_scored_entry_and_prediction_are_stored(api, conn):
    posting_id = f"ci-{uuid.uuid4()}"
    r = api.post("/score", json=with_fields(VALID, posting_id=posting_id))
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "1" and body["posting_id"] == posting_id
    assert 0 <= body["score"] <= 1
    predictions = conn.execute(
        sa.text("SELECT model_version, score FROM predictions WHERE posting_id = :p"),
        {"p": posting_id},
    ).all()
    assert len(predictions) == 1
    assert predictions[0].model_version == "1"
    assert predictions[0].score == pytest.approx(body["score"])
    entry = conn.execute(
        sa.text("SELECT header, lines FROM scored_entries WHERE posting_id = :p"),
        {"p": posting_id},
    ).one()
    assert entry.header["posting_id"] == posting_id
    assert len(entry.lines) == len(VALID["lines"])


def test_bad_payload_is_422_and_not_stored(api, conn):
    posting_id = f"ci-{uuid.uuid4()}"
    r = api.post("/score", json=single_line(with_fields(VALID, posting_id=posting_id)))
    assert r.status_code == 422
    assert {"code": "too_few_lines", "field": "lines"} in [
        {"code": e["code"], "field": e["field"]} for e in r.json()["errors"]
    ]
    stored = conn.execute(
        sa.text("SELECT count(*) FROM scored_entries WHERE posting_id = :p"), {"p": posting_id}
    ).scalar_one()
    assert stored == 0


def test_metrics_count_the_requests(api):
    assert 'api_requests_total{endpoint="/score",status="200"}' in api.get("/metrics").text


def test_changed_entry_under_a_stored_posting_id_is_a_409(api, conn):
    posting_id = f"ci-{uuid.uuid4()}"
    entry = with_fields(VALID, posting_id=posting_id)
    assert api.post("/score", json=entry).status_code == 200
    assert api.post("/score", json=entry).status_code == 200
    r = api.post("/score", json=with_fields(entry, text="changed"))
    assert r.status_code == 409
    assert r.json()["errors"][0]["code"] == "posting_id_conflict"
    stored = conn.execute(
        sa.text("SELECT count(*) FROM predictions WHERE posting_id = :p"), {"p": posting_id}
    ).scalar_one()
    assert stored == 2


def test_identical_resend_with_negative_zero_tax_rate_is_not_a_conflict(api, conn):
    """Postgres stores -0.0 as 0.0 in jsonb; an identical resend must still be accepted."""
    posting_id = f"ci-{uuid.uuid4()}"
    entry = with_fields(VALID, posting_id=posting_id)
    entry["lines"][0]["tax_rate"] = -0.0
    assert [api.post("/score", json=entry).status_code for _ in range(2)] == [200, 200]
    counts = conn.execute(
        sa.text(
            "SELECT (SELECT count(*) FROM scored_entries WHERE posting_id = :p),"
            " (SELECT count(*) FROM predictions WHERE posting_id = :p)"
        ),
        {"p": posting_id},
    ).one()
    assert tuple(counts) == (1, 2)


def test_json_number_amount_keeps_its_precision(api):
    text = json.dumps(with_fields(VALID, posting_id=f"ci-{uuid.uuid4()}"))
    text = text.replace('"amount": 100.0', '"amount": 1.00000000000000001')
    r = api.post("/score", content=text, headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert ("amount_too_precise", "lines.0.amount") in [
        (e["code"], e["field"]) for e in r.json()["errors"]
    ]
