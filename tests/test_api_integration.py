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


def test_sample_working_paper_on_postgres(api, conn):
    """Task 13 on Postgres: JSONB period filter, identity insert, bytea snapshot, jsonb selection."""
    run = uuid.uuid4().hex[:8]
    # 09 and 13 sit just outside the period: the date filter must exclude them.
    for day in (9, 10, 11, 12, 13):
        date = f"2023-07-{day:02d}"
        entry = with_fields(
            VALID,
            posting_id=f"ci-sample-{run}-{day:02d}",
            posting_date=date,
            document_date=date,
            entered_date=f"{date}T{'21' if day == 11 else '10'}:00:00",
        )
        assert api.post("/score", json=entry).status_code == 200
    predictions = "SELECT count(*) FROM predictions"
    before = conn.execute(sa.text(predictions)).scalar_one()
    r = api.post("/sample", json={"period_start": "2023-07-10", "period_end": "2023-07-12", "k": 2})
    assert r.status_code == 200
    paper = r.json()
    assert paper["population"] >= 3 and paper["k"] == 2 and len(paper["selected"]) == 2
    assert paper["model_version"] == "1" and paper["run_id"]
    everything = api.post(
        "/sample", json={"period_start": "2023-07-10", "period_end": "2023-07-12", "k": 10_000}
    ).json()
    ids = {entry["posting_id"] for entry in everything["selected"]}
    assert len(ids) == everything["population"]  # K above the population selects all of it
    assert {f"ci-sample-{run}-{day}" for day in (10, 11, 12)} <= ids
    assert not {f"ci-sample-{run}-{day:02d}" for day in (9, 13)} & ids
    conn.rollback()  # end the implicit transaction so the count reads the latest commit
    assert conn.execute(sa.text(predictions)).scalar_one() == before
    again = api.get(f"/sample/{paper['id']}")
    assert again.status_code == 200 and again.json() == paper
    markdown = api.get(f"/sample/{paper['id']}.md")
    assert markdown.status_code == 200 and paper["data_hash"] in markdown.text
    stored = conn.execute(
        sa.text("SELECT data_hash, period_start, period_end FROM working_papers WHERE id = :i"),
        {"i": paper["id"]},
    ).one()
    assert stored.data_hash == paper["data_hash"]
    assert (str(stored.period_start), str(stored.period_end)) == ("2023-07-10", "2023-07-12")


def test_feedback_on_scored_entry_is_durable(api, conn):
    posting_id = f"feedback-{uuid.uuid4()}"
    assert api.post("/score", json=with_fields(VALID, posting_id=posting_id)).status_code == 200
    feedback = {"posting_id": posting_id, "decision": "overrule", "reason": "Invoice reconciled"}
    assert api.post("/feedback", json=feedback).status_code == 201
    row = conn.execute(
        sa.text("SELECT decision, reason FROM overrules WHERE posting_id=:posting_id"), feedback
    ).one()
    assert tuple(row) == ("overrule", "Invoice reconciled")
