"""Build-a-sample mode (Task 13): re-scoring a period, the working paper and its reproducibility.

The models are registered on a per-test SQLite MLflow registry and the entries are stored in a
per-test SQLite API database, with the fixtures of ``test_api``.
"""

import hashlib
import json
import shutil
import subprocess
from datetime import date

import httpx
import pandas as pd
import pytest
import sqlalchemy as sa
import test_api
from api_payloads import VALID
from constant_model import ConstantModel
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry
from test_api import register

from jerisk.api import db
from jerisk.api.model_holder import ModelHolder
from jerisk.data.split import split_by_year
from jerisk.evaluation.topk import production_k
from jerisk.sampling import working_paper
from jerisk.sampling.working_paper import (
    EmptyPopulation,
    SnapshotMismatch,
    build_sample,
    rank_entries,
    regenerate,
)

# The Model API test fixtures, reused by name (assigned, not imported, so that test arguments
# naming them do not read as redefinitions).
registry = test_api.registry
rt_model = test_api.rt_model
database_url = test_api.database_url
make_client = test_api.make_client
client_no_model = test_api.client_no_model

D1 = date(2024, 1, 1)
D2 = date(2024, 3, 31)


# --- stored entries -----------------------------------------------------------------------


def stored_entries(lines: pd.DataFrame, prefix: str = "") -> list[dict]:
    """``scored_entries`` rows for ledger lines, in the API's stored form (``entry_record``)."""
    out = []
    for posting_id, group in lines.groupby("posting_id", sort=True):
        first = group.iloc[0]
        header = {
            "posting_id": f"{prefix}{posting_id}",
            "posting_date": first["posting_date"].date().isoformat(),
            "document_date": first["document_date"].date().isoformat(),
            "entered_date": first["entered_date"].isoformat(),
            "user": first["user"],
            "text": "" if pd.isna(first["text"]) else first["text"],
        }
        body = [
            {
                "gl_account": int(row.gl_account),
                "amount": float(row.amount),
                "cd_flag": row.cd_flag,
                "tax_rate": float(row.tax_rate) + 0.0,
            }
            for row in group.itertuples()
        ]
        out.append({"posting_id": header["posting_id"], "header": header, "lines": body})
    return out


def store(engine, entries: list[dict], versions: tuple[str, ...] = ("1",)) -> None:
    """Insert entries and one prediction per entry and version (the monitoring traffic)."""
    now = pd.Timestamp("2026-12-01", tz="UTC").to_pydatetime()
    with engine.begin() as conn:
        conn.execute(db.scored_entries.insert(), [{**e, "received_at": now} for e in entries])
        conn.execute(
            db.predictions.insert(),
            [
                {
                    "posting_id": e["posting_id"],
                    "scored_at": now,
                    "model_version": version,
                    "score": 0.5,
                    "latency_ms": 1.0,
                }
                for version in versions
                for e in entries
            ],
        )


def count(engine, table) -> int:
    with engine.connect() as conn:
        return conn.execute(sa.select(sa.func.count()).select_from(table)).scalar_one()


def handmade(posting_id: str, entered: str, amount: float, account: int = 3400) -> dict:
    """One balanced two-line entry posted on the day it was entered."""
    day = entered[:10]
    return {
        "posting_id": posting_id,
        "header": {
            "posting_id": posting_id,
            "posting_date": day,
            "document_date": day,
            "entered_date": entered,
            "user": "David",
            "text": "Rake",
        },
        "lines": [
            {"gl_account": account, "amount": amount, "cd_flag": "D", "tax_rate": 0.0},
            {"gl_account": 1600, "amount": amount, "cd_flag": "C", "tax_rate": 0.0},
        ],
    }


@pytest.fixture
def engine(database_url):
    engine = sa.create_engine(database_url)
    yield engine
    engine.dispose()


@pytest.fixture(scope="module")
def ledger_2024(sample_ledger):
    return split_by_year(sample_ledger)[1]


@pytest.fixture
def conn_with_entries(engine, ledger_2024):
    store(engine, stored_entries(ledger_2024))
    return engine


@pytest.fixture
def conn_with_rescored_entries(engine, ledger_2024):
    """Every entry scored three times, under versions 1, 2 and 1 again."""
    store(engine, stored_entries(ledger_2024), versions=("1", "2", "1"))
    return engine


@pytest.fixture
def conn_small(engine):
    entries = [
        handmade("s-1", "2024-02-05T10:00:00", 120.0),
        handmade("s-2", "2024-02-06T10:00:00", 130.0),
        handmade("s-3", "2024-02-07T10:00:00", 140.0),
    ]
    store(engine, entries)
    engine.population = len(entries)
    return engine


@pytest.fixture
def holder(registry, rt_model):
    register(rt_model)
    holder = ModelHolder(refresh_seconds=60, registry=CollectorRegistry())
    assert holder.refresh()
    return holder


@pytest.fixture
def promote_v2(registry):
    def promote() -> str:
        return register(ConstantModel(0.99))

    return promote


def add_traffic(engine, period: tuple[date, date]) -> None:
    """New entries inside the period, and new predictions for the stored ones."""
    start = period[0].isoformat()
    new = [
        handmade("new-1", f"{start}T23:00:00", 9_000_000.0),
        handmade("new-2", f"{start}T10:00:00", 500.0),
    ]
    store(engine, new, versions=("1", "2"))
    with engine.begin() as conn:
        ids = conn.execute(sa.select(db.scored_entries.c.posting_id)).scalars().all()
        conn.execute(
            db.predictions.insert(),
            [
                {
                    "posting_id": pid,
                    "scored_at": pd.Timestamp("2026-12-02", tz="UTC").to_pydatetime(),
                    "model_version": "2",
                    "score": 0.99,
                    "latency_ms": 1.0,
                }
                for pid in ids
            ],
        )


# --- test 7 (reproducibility), from the Task 13 brief -------------------------------------


def _same(a, b):
    return (a.selected_ids, a.selected_scores, a.data_hash, a.run_id, a.model_version) == (
        b.selected_ids,
        b.selected_scores,
        b.data_hash,
        b.run_id,
        b.model_version,
    )


def test_regenerate_matches(conn_with_entries, holder):
    p = build_sample(D1, D2, 25, conn_with_entries, holder)
    assert _same(regenerate(p.id, conn_with_entries), p)


def test_unchanged_after_new_traffic_and_promotion(conn_with_entries, holder, promote_v2):
    p = build_sample(D1, D2, 25, conn_with_entries, holder)
    add_traffic(conn_with_entries, period=(D1, D2))
    promote_v2()
    holder.refresh()
    assert holder.version == "2"  # the promotion was picked up
    assert _same(regenerate(p.id, conn_with_entries), p)


def test_one_version_no_duplicates(conn_with_rescored_entries, holder):
    p = build_sample(D1, D2, 25, conn_with_rescored_entries, holder)
    assert len(set(p.population_ids)) == len(p.population_ids) and p.model_version == holder.version


def test_k_larger_than_population(conn_small, holder):
    assert (
        len(build_sample(D1, D2, 10_000, conn_small, holder).selected_ids) == conn_small.population
    )


@pytest.fixture
def client_with_paper(registry, rt_model, make_client, database_url, ledger_2024):
    register(rt_model)
    engine = sa.create_engine(database_url)
    store(engine, stored_entries(ledger_2024))
    engine.dispose()
    client = make_client()
    r = client.post(
        "/sample", json={"period_start": D1.isoformat(), "period_end": D2.isoformat(), "k": 25}
    )
    assert r.status_code == 200 and r.json()["id"] == 1
    return client


def test_markdown_download(client_with_paper):
    r = client_with_paper.get("/sample/1.md")
    assert r.status_code == 200 and "data hash" in r.text.lower()


# --- the paper: population, ranking, snapshot ---------------------------------------------


def period_ids(entries: list[dict], start: date, end: date) -> list[str]:
    return sorted(
        e["posting_id"]
        for e in entries
        if start.isoformat() <= e["header"]["posting_date"] <= end.isoformat()
    )


def test_population_is_the_period_and_scores_are_the_holder_versions(
    conn_with_entries, holder, rt_model, ledger_2024
):
    entries = stored_entries(ledger_2024)
    p = build_sample(D1, D2, 25, conn_with_entries, holder)
    assert list(p.population_ids) == period_ids(entries, D1, D2)
    in_period = ledger_2024[ledger_2024["posting_id"].isin(p.population_ids)]
    expected = rt_model.predict(None, in_period).set_index("posting_id")["score"]
    for posting_id, score in zip(p.selected_ids, p.selected_scores, strict=True):
        assert score == pytest.approx(expected[posting_id])


def test_ranking_is_score_descending_ties_by_posting_id():
    scores = {"b": 0.5, "a": 0.5, "c": 0.9, "d": 0.1}
    assert rank_entries(scores) == [("c", 0.9), ("a", 0.5), ("b", 0.5), ("d", 0.1)]


def test_selection_is_the_k_riskiest(conn_with_entries, holder):
    p = build_sample(D1, D2, 25, conn_with_entries, holder)
    snapshot = json.loads(stored_row(conn_with_entries, p.id).snapshot)
    ranked = rank_entries(dict(snapshot["entries"]))
    assert list(p.selected_ids) == [pid for pid, _ in ranked[:25]]
    assert list(p.selected_scores) == [score for _, score in ranked[:25]]


def stored_row(engine, paper_id: int):
    with engine.connect() as conn:
        return conn.execute(
            sa.select(db.working_papers).where(db.working_papers.c.id == paper_id)
        ).one()


def test_snapshot_is_canonical_json_and_hashed(conn_with_entries, holder):
    p = build_sample(D1, D2, 25, conn_with_entries, holder)
    row = stored_row(conn_with_entries, p.id)
    snapshot = json.loads(row.snapshot)
    assert set(snapshot) == {
        "id",
        "created_at",
        "entries",
        "k",
        "model_version",
        "run_id",
        "period_start",
        "period_end",
        "selected",
    }
    assert [pid for pid, _ in snapshot["entries"]] == sorted(p.population_ids)
    assert (
        snapshot["k"],
        snapshot["model_version"],
        snapshot["run_id"],
        snapshot["period_start"],
        snapshot["period_end"],
    ) == (25, p.model_version, p.run_id, D1.isoformat(), D2.isoformat())
    # Everything the paper shows: each selected entry with its score and reasons, in rank order.
    assert snapshot["selected"] == [
        [e.posting_id, e.score, [dict(r) for r in e.reasons]] for e in p.selected
    ]
    assert row.snapshot == json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode()
    assert row.data_hash == hashlib.sha256(row.snapshot).hexdigest() == p.data_hash
    assert (row.period_start, row.period_end, row.k) == (D1, D2, 25)
    assert (row.model_version, row.run_id) == (p.model_version, p.run_id)


def test_run_id_is_the_versions_run(conn_with_entries, holder):
    import mlflow

    p = build_sample(D1, D2, 25, conn_with_entries, holder)
    expected = mlflow.MlflowClient().get_model_version("je-risk", p.model_version).run_id
    assert p.run_id == expected and p.run_id


def test_paper_writes_no_predictions(conn_with_entries, holder):
    """Ruling 1: monitoring must not see the re-scores of a paper."""
    before = count(conn_with_entries, db.predictions)
    build_sample(D1, D2, 25, conn_with_entries, holder)
    assert count(conn_with_entries, db.predictions) == before


def test_default_k_is_one_percent_of_the_population(conn_with_entries, holder, ledger_2024):
    p = build_sample(D1, D2, None, conn_with_entries, holder)
    n = len(period_ids(stored_entries(ledger_2024), D1, D2))
    assert p.k == production_k(n) and len(p.selected_ids) == production_k(n)


def test_empty_population_stores_no_paper(conn_with_entries, holder):
    with pytest.raises(EmptyPopulation):
        build_sample(date(2023, 1, 1), date(2023, 1, 31), 5, conn_with_entries, holder)
    assert count(conn_with_entries, db.working_papers) == 0


# --- reasons ------------------------------------------------------------------------------


@pytest.fixture
def conn_flags(engine, rt_model):
    q99 = rt_model.reference.account_quantiles[3400][99]
    entries = [
        handmade("f-plain", "2024-02-07T10:00:00", 123.45),  # Wednesday, office hours
        handmade("f-weekend", "2024-02-10T10:00:00", 123.45),  # Saturday
        handmade("f-early", "2024-02-07T06:59:00", 123.45),
        handmade("f-evening", "2024-02-07T19:00:00", 123.45),  # 19:00 is after hours
        handmade("f-round", "2024-02-07T10:00:00", 300.0),
        handmade("f-large", "2024-02-07T10:00:00", round(q99 + 1000.37, 2)),
    ]
    store(engine, entries)
    return engine


def reason_codes(paper) -> dict[str, list[str]]:
    return {e.posting_id: [r["code"] for r in e.reasons] for e in paper.selected}


def test_reasons_are_the_rule_flags_that_apply(conn_flags, holder):
    p = build_sample(D1, D2, 100, conn_flags, holder)
    codes = reason_codes(p)
    assert codes["f-plain"] == []
    assert codes["f-weekend"] == ["weekend"]
    assert codes["f-early"] == ["after_hours"]
    assert codes["f-evening"] == ["after_hours"]
    assert codes["f-round"] == ["round_amount"]
    assert codes["f-large"] == ["account_top_1pct"]


def test_top_1pct_of_an_unknown_account_uses_all_accounts(engine, rt_model, holder):
    reference = rt_model.reference
    unknown = 9999
    assert unknown not in reference.account_quantiles
    pooled_q99 = reference.pooled_quantiles[99]
    store(
        engine,
        [
            handmade("u-big", "2024-02-07T10:00:00", round(pooled_q99 + 1000.37, 2), unknown),
            handmade("u-small", "2024-02-07T10:00:00", 1.23, unknown),
        ],
    )
    p = build_sample(D1, D2, 10, engine, holder)
    assert reason_codes(p) == {"u-big": ["account_top_1pct"], "u-small": []}


def test_reason_wording_is_factual(conn_flags, holder):
    p = build_sample(D1, D2, 100, conn_flags, holder)
    texts = [r["text"] for e in p.selected for r in e.reasons]
    assert texts and all(text.strip() for text in texts)
    for text in texts + [p.to_markdown()]:
        lowered = text.lower()
        assert "fraud" not in lowered and "suspicious" not in lowered


def test_reasons_are_stored_with_the_selection(conn_flags, holder):
    p = build_sample(D1, D2, 100, conn_flags, holder)
    selected = stored_row(conn_flags, p.id).selected
    assert [s["posting_id"] for s in selected] == list(p.selected_ids)
    assert [s["reasons"] for s in selected] == [list(e.reasons) for e in p.selected]


# --- regenerate: snapshot only ------------------------------------------------------------


def test_regenerate_needs_neither_model_nor_entries(conn_flags, holder, monkeypatch):
    p = build_sample(D1, D2, 100, conn_flags, holder)
    with conn_flags.begin() as conn:
        conn.execute(db.predictions.delete())
        conn.execute(db.scored_entries.delete())

    def forbidden(*args, **kwargs):
        raise AssertionError("regenerate must not recompute features or load a model")

    monkeypatch.setattr(working_paper, "build_entry_features", forbidden)
    again = regenerate(p.id, conn_flags)
    assert _same(again, p)
    assert again.selected == p.selected
    assert again.to_markdown() == p.to_markdown()


def test_markdown_is_regenerated_byte_for_byte(conn_with_entries, holder):
    p = build_sample(D1, D2, 25, conn_with_entries, holder)
    text = p.to_markdown()
    assert regenerate(p.id, conn_with_entries).to_markdown() == text
    for value in (p.model_version, p.run_id, p.data_hash, *p.selected_ids):
        assert working_paper._cell(value) in text  # values are written Markdown-escaped


def test_tampered_snapshot_is_refused(conn_with_entries, holder):
    p = build_sample(D1, D2, 25, conn_with_entries, holder)
    row = stored_row(conn_with_entries, p.id)
    with conn_with_entries.begin() as conn:
        conn.execute(
            db.working_papers.update()
            .where(db.working_papers.c.id == p.id)
            .values(snapshot=row.snapshot.replace(b'"k":25', b'"k":26'))
        )
    with pytest.raises(SnapshotMismatch):
        regenerate(p.id, conn_with_entries)


def test_regenerate_unknown_paper(engine):
    with pytest.raises(LookupError):
        regenerate(42, engine)


# --- API ----------------------------------------------------------------------------------


@pytest.fixture
def api(registry, rt_model, make_client, database_url, ledger_2024):
    register(rt_model)
    engine = sa.create_engine(database_url)
    store(engine, stored_entries(ledger_2024))
    engine.dispose()
    return make_client()


def body(**overrides) -> dict:
    return {"period_start": D1.isoformat(), "period_end": D2.isoformat(), "k": 25, **overrides}


def test_post_sample_answers_the_paper(api):
    r = api.post("/sample", json=body())
    assert r.status_code == 200
    paper = r.json()
    assert set(paper) == {
        "id",
        "created_at",
        "period_start",
        "period_end",
        "k",
        "population",
        "model_version",
        "run_id",
        "data_hash",
        "selected",
    }
    assert paper["model_version"] == "1" and paper["k"] == 25 and len(paper["selected"]) == 25
    first = paper["selected"][0]
    assert set(first) == {"rank", "posting_id", "score", "reasons"}
    assert first["rank"] == 1 and 0 <= first["score"] <= 1
    assert api.get(f"/sample/{paper['id']}").json() == paper


def test_k_may_be_a_digit_string_or_omitted(api):
    assert api.post("/sample", json=body(k="7")).json()["k"] == 7
    omitted = {"period_start": D1.isoformat(), "period_end": D2.isoformat()}
    paper = api.post("/sample", json=omitted).json()
    assert paper["k"] == production_k(paper["population"])


def test_markdown_is_an_attachment(client_with_paper):
    r = client_with_paper.get("/sample/1.md")
    assert r.headers["content-type"].startswith("text/markdown")
    assert "attachment" in r.headers["content-disposition"]
    assert r.text == client_with_paper.get("/sample/1.md").text


@pytest.mark.parametrize(
    ("payload", "code", "field"),
    [
        (body(period_start=20240101), "field_invalid", "period_start"),
        (body(period_start="2024-1-1"), "field_invalid", "period_start"),
        (body(period_end="2024-02-30"), "field_invalid", "period_end"),
        (body(period_end=None), "field_invalid", "period_end"),
        ({"period_end": "2024-03-31", "k": 5}, "field_invalid", "period_start"),
        (body(period_start="2024-04-01"), "field_invalid", "period_end"),
        (body(k=0), "field_invalid", "k"),
        (body(k=-1), "field_invalid", "k"),
        (body(k=2.5), "field_invalid", "k"),
        (body(k=25.0), "field_invalid", "k"),
        (body(k="25.0"), "field_invalid", "k"),
        (body(k=" 25"), "field_invalid", "k"),
        (body(k="-3"), "field_invalid", "k"),
        (body(k=True), "field_invalid", "k"),
        (body(k=10**40), "field_invalid", "k"),
        (body(k="9" * 5000), "field_invalid", "k"),
        (body(period_start="2023-01-01", period_end="2023-01-31"), "period_empty", "period"),
    ],
)
def test_sample_422_follows_the_contract(api, payload, code, field):
    r = api.post("/sample", json=payload)
    assert r.status_code == 422
    errors = r.json()["errors"]
    assert set(r.json()) == {"errors"}
    assert all(set(e) == {"code", "field", "message"} and e["message"] for e in errors)
    assert (code, field) in [(e["code"], e["field"]) for e in errors]


def test_sample_body_not_json(api):
    r = api.post("/sample", content=b"{", headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert r.json()["errors"][0]["code"] == "field_invalid"


def test_empty_period_stores_no_paper(api, database_url):
    api.post("/sample", json=body(period_start="2023-01-01", period_end="2023-01-31"))
    engine = sa.create_engine(database_url)
    try:
        assert count(engine, db.working_papers) == 0
    finally:
        engine.dispose()


def test_sample_needs_a_model(client_no_model):
    assert client_no_model.post("/sample", json=body()).status_code == 503


def test_sample_validation_does_not_depend_on_a_model(client_no_model):
    assert client_no_model.post("/sample", json=body(k=0)).status_code == 422


@pytest.mark.parametrize("path", ["/sample/99", "/sample/99.md", "/sample/abc", "/sample/0x1.md"])
def test_unknown_paper_is_404(api, path):
    assert api.get(path).status_code == 404


def test_api_sample_writes_no_predictions(api, database_url):
    engine = sa.create_engine(database_url)
    try:
        before = count(engine, db.predictions)
        assert api.post("/sample", json=body()).status_code == 200
        assert count(engine, db.predictions) == before
    finally:
        engine.dispose()


def test_sample_route_in_openapi(api):
    spec = api.get("/openapi.json").json()
    post = spec["paths"]["/sample"]["post"]
    schema = post["requestBody"]["content"]["application/json"]["schema"]
    assert {"period_start", "period_end", "k"} <= set(schema["properties"])
    assert "/sample/{paper_id}.md" in spec["paths"]


def test_regenerated_paper_survives_a_new_client(api, make_client):
    paper = api.post("/sample", json=body()).json()
    other: TestClient = make_client()
    assert other.get(f"/sample/{paper['id']}").json() == paper


# --- Markdown escaping (security review) --------------------------------------------------

HOSTILE_ID = "x](javascript:alert(1)) <img src=x> | *b*\r\nnext"


def test_hostile_posting_id_is_literal_text_in_the_markdown(engine, holder):
    store(engine, [handmade(HOSTILE_ID, "2024-02-07T10:00:00", 123.45)])
    text = build_sample(D1, D2, 1, engine, holder).to_markdown()
    # CR and LF are shown as the visible escapes \r and \n (Markdown source: \\r\\n).
    escaped = r"x\]\(javascript\:alert\(1\)\) &lt;img src=x&gt; \| \*b\*\\r\\nnext"
    (row,) = [line for line in text.splitlines() if line.startswith("| 1 |")]
    assert escaped in row
    cells = row.replace(r"\|", "")
    assert cells.count("|") == 5  # four cells: the row's own separators only
    assert "<" not in row and ">" not in row and "](" not in row
    assert "\r" not in text


def test_cell_escapes_every_markdown_metacharacter():
    assert working_paper._cell("a&b<c>d\\e`f*g_h[i]j(k)l#m|n!o") == (
        # the backslash is first shown as \\ (visible text), then Markdown-escaped
        r"a&amp;b&lt;c&gt;d\\\\e\`f\*g\_h\[i\]j\(k\)l\#m\|n\!o"
    )


def test_cell_escapes_autolink_characters():
    """GFM autolinks need ':' (URLs), '.' (www.) or '@' (emails); '~' is strikethrough."""
    assert working_paper._cell("https://evil.example/x") == r"https\://evil\.example/x"
    assert working_paper._cell("www.evil.example") == r"www\.evil\.example"
    assert working_paper._cell("a@b.example ~s~") == r"a\@b\.example \~s\~"


AUTOLINK_IDS = ["https://evil.example/x", "www.evil.example", "a@b.example"]


def test_autolink_posting_ids_render_no_link(engine, holder):
    store(
        engine,
        [handmade(pid, "2024-02-07T10:00:00", 123.45 + i) for i, pid in enumerate(AUTOLINK_IDS)],
    )
    text = build_sample(D1, D2, 3, engine, holder).to_markdown()
    for pid in AUTOLINK_IDS:
        assert pid not in text and working_paper._cell(pid) in text
    pandoc = shutil.which("pandoc")
    if pandoc is None:
        pytest.skip("pandoc is not installed: the rendering check needs it")
    html = subprocess.run(
        [pandoc, "-f", "gfm", "-t", "html"], input=text, capture_output=True, text=True, check=True
    ).stdout
    assert "<a" not in html and "<img" not in html


def test_markdown_numbers_go_through_the_escaping_helper(conn_small, holder, monkeypatch):
    p = build_sample(D1, D2, 2, conn_small, holder)
    seen = []
    real = working_paper._cell
    monkeypatch.setattr(working_paper, "_cell", lambda v: seen.append(v) or real(v))
    text = p.to_markdown()
    assert p.id in seen and p.k in seen and len(p.population_ids) in seen
    assert all(f"{e.score:.4f}" in seen and e.rank in seen for e in p.selected)
    assert r"0\." in text  # scores are written escaped too


# --- tamper evidence (decision 2026-12-04: the snapshot covers everything shown) ------------


def tamper(engine, paper_id: int, **values) -> None:
    with engine.begin() as conn:
        conn.execute(
            db.working_papers.update().where(db.working_papers.c.id == paper_id).values(**values)
        )


@pytest.mark.parametrize(
    "change",
    [
        {"period_start": date(2023, 12, 1)},
        {"period_end": date(2024, 4, 30)},
        {"k": 3},
        {"model_version": "9"},
        {"run_id": "other"},
    ],
    ids=["period_start", "period_end", "k", "model_version", "run_id"],
)
def test_edited_column_is_a_snapshot_mismatch(conn_flags, holder, change):
    p = build_sample(D1, D2, 4, conn_flags, holder)
    tamper(conn_flags, p.id, **change)
    with pytest.raises(SnapshotMismatch):
        regenerate(p.id, conn_flags)


def test_edited_reasons_are_a_snapshot_mismatch(conn_flags, holder):
    p = build_sample(D1, D2, 100, conn_flags, holder)
    selected = [dict(item) for item in stored_row(conn_flags, p.id).selected]
    target = next(i for i, item in enumerate(selected) if item["reasons"])
    selected[target] = {**selected[target], "reasons": []}
    tamper(conn_flags, p.id, selected=selected)
    with pytest.raises(SnapshotMismatch):
        regenerate(p.id, conn_flags)


def test_edited_score_in_selection_is_a_snapshot_mismatch(conn_flags, holder):
    p = build_sample(D1, D2, 100, conn_flags, holder)
    selected = [dict(item) for item in stored_row(conn_flags, p.id).selected]
    selected[0] = {**selected[0], "score": 0.0}
    tamper(conn_flags, p.id, selected=selected)
    with pytest.raises(SnapshotMismatch):
        regenerate(p.id, conn_flags)


def test_untouched_paper_regenerates_with_the_same_hash(conn_flags, holder):
    p = build_sample(D1, D2, 100, conn_flags, holder)
    first, second = regenerate(p.id, conn_flags), regenerate(p.id, conn_flags)
    assert first == second == p
    row = stored_row(conn_flags, p.id)
    assert hashlib.sha256(row.snapshot).hexdigest() == row.data_hash == p.data_hash


# --- review fixes: integrity errors and models without a reference --------------------------


def test_tampered_paper_is_an_explicit_integrity_error(api, database_url, caplog):
    paper = api.post("/sample", json=body()).json()
    engine = sa.create_engine(database_url)
    try:
        tamper(engine, paper["id"], period_end=date(2024, 6, 30))
    finally:
        engine.dispose()
    for path in (f"/sample/{paper['id']}", f"/sample/{paper['id']}.md"):
        r = api.get(path)
        assert r.status_code == 500
        assert r.json() == {
            "code": "paper_integrity_failed",
            "detail": "working paper integrity check failed",
        }
    logged = [r for r in caplog.records if r.name == "jerisk.api.main" and r.levelname == "ERROR"]
    assert len(logged) == 2 and "integrity check failed" in logged[0].getMessage()


def test_model_without_reference_fails_fast(conn_small, registry, monkeypatch):
    register(ConstantModel(0.5))
    holder = ModelHolder(refresh_seconds=60, registry=CollectorRegistry())
    assert holder.refresh()

    def forbidden(*args, **kwargs):
        raise AssertionError("the period must not be read before the reference is checked")

    monkeypatch.setattr(db, "entries_lines", forbidden)
    with pytest.raises(working_paper.ModelNotReadyForSampling):
        build_sample(D1, D2, 2, conn_small, holder)
    assert count(conn_small, db.working_papers) == 0


def test_api_model_without_reference_is_503(registry, make_client, database_url):
    register(ConstantModel(0.5))
    client = make_client()
    r = client.post("/sample", json=body())
    assert r.status_code == 503
    assert r.json() == {"code": "sampling_unavailable", "detail": "model not ready for sampling"}


# --- Codex review of PR #19 -----------------------------------------------------------------


def test_snapshot_binds_the_id_and_creation_time(conn_flags, holder):
    p = build_sample(D1, D2, 4, conn_flags, holder)
    row = stored_row(conn_flags, p.id)
    snapshot = json.loads(row.snapshot)
    assert snapshot["id"] == p.id
    assert snapshot["created_at"] == p.created_at.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    assert row.data_hash == hashlib.sha256(row.snapshot).hexdigest() == p.data_hash


@pytest.mark.parametrize(
    "shift",
    [pd.Timedelta(days=1), pd.Timedelta(microseconds=1)],
    ids=["one_day", "one_microsecond"],
)
def test_edited_creation_time_is_a_snapshot_mismatch(conn_flags, holder, shift):
    p = build_sample(D1, D2, 4, conn_flags, holder)
    tamper(conn_flags, p.id, created_at=(pd.Timestamp(p.created_at) + shift).to_pydatetime())
    with pytest.raises(SnapshotMismatch):
        regenerate(p.id, conn_flags)


def test_reassigned_identity_is_a_snapshot_mismatch(conn_flags, holder):
    """Codex's probe: the same row under a fresh id keeps its hash but must not regenerate."""
    p = build_sample(D1, D2, 4, conn_flags, holder)
    tamper(conn_flags, p.id, id=p.id + 100)
    with pytest.raises(SnapshotMismatch):
        regenerate(p.id + 100, conn_flags)


def test_paper_states_the_population_and_the_trust_boundary(conn_small, holder):
    text = build_sample(D1, D2, 2, conn_small, holder).to_markdown()
    plain = text.replace("\\", "")
    assert "Every journal entry posted in the period was scored" not in plain
    assert "stored by this system when the sample was built" in plain
    assert "not necessarily the complete general ledger" in plain
    assert "independently kept copy of the data hash" in plain


@pytest.mark.parametrize(
    ("raw", "shown"),
    [
        ("JE A", "JE A"),
        ("JE\nA", "JE\\nA"),
        ("JE\rA\tB", "JE\\rA\\tB"),
        ("a\\b", "a\\\\b"),
        ("x\x00y\x7fz\x85", "x\\u{0000}y\\u{007F}z\\u{0085}"),
        ("JE  A", "JE\\u{0020}\\u{0020}A"),  # Codex re-review of #19: repeated spaces
        (" JE A ", "\\u{0020}JE A\\u{0020}"),
        ("JE\u00a0A", "JE\\u{00A0}A"),  # no-break space looks like a space
    ],
)
def test_visible_text_is_unambiguous(raw, shown):
    assert working_paper.visible_text(raw) == shown


def test_frontend_shows_text_exactly_like_the_paper():
    from display import visible_text as frontend_visible

    for raw in (
        "JE A",
        "JE\nA",
        "JE\rA\tB",
        "a\\b",
        "x\x00y\x7fz\x85\u2028",
        "é",
        "JE  A",
        " a ",
        "a\u00a0b",
    ):
        assert frontend_visible(raw) == working_paper.visible_text(raw)


LOOKALIKE_IDS = ["JE A", "JE\nA"]


def test_ids_that_looked_alike_differ_in_the_markdown(engine, holder):
    store(
        engine,
        [handmade(pid, "2024-02-07T10:00:00", 123.45 + i) for i, pid in enumerate(LOOKALIKE_IDS)],
    )
    text = build_sample(D1, D2, 2, engine, holder).to_markdown()
    rows = [line for line in text.splitlines() if line.startswith(("| 1 |", "| 2 |"))]
    cells = sorted(row.split(" | ")[1] for row in rows)
    assert cells == ["JE A", "JE\\\\nA"]  # Markdown source of the visible text JE\nA
    pandoc = shutil.which("pandoc")
    if pandoc is None:
        pytest.skip("pandoc is not installed: the rendering check needs it")
    html = subprocess.run(
        [pandoc, "-f", "gfm", "-t", "html"], input=text, capture_output=True, text=True, check=True
    ).stdout
    assert "<td>JE A</td>" in html and "<td>JE\\nA</td>" in html


@pytest.mark.parametrize(
    "selected",
    [None, {"posting_id": "x"}, "text", 3, [None], [{"posting_id": "x"}], [[1, 2]]],
    ids=["null", "object", "string", "number", "null_item", "partial_item", "array_item"],
)
def test_malformed_stored_selection_is_a_snapshot_mismatch(conn_flags, holder, selected):
    p = build_sample(D1, D2, 4, conn_flags, holder)
    tamper(conn_flags, p.id, selected=selected)
    with pytest.raises(SnapshotMismatch):
        regenerate(p.id, conn_flags)


@pytest.mark.parametrize(
    "snapshot",
    [b"null", b"[]", b"{", b'{"k":2}', b"\xff"],
    ids=["null", "array", "truncated", "partial", "not_utf8"],
)
def test_malformed_snapshot_is_a_snapshot_mismatch(conn_flags, holder, snapshot):
    """The hash is rewritten too, so only the shape check can refuse it."""
    p = build_sample(D1, D2, 4, conn_flags, holder)
    tamper(conn_flags, p.id, snapshot=snapshot, data_hash=hashlib.sha256(snapshot).hexdigest())
    with pytest.raises(SnapshotMismatch):
        regenerate(p.id, conn_flags)


def test_null_selection_is_an_integrity_error_on_every_surface(api, database_url):
    from api_contract import PAPER_INTEGRITY_MESSAGE
    from app import create_app as create_frontend

    paper = api.post("/sample", json=body()).json()
    engine = sa.create_engine(database_url)
    try:
        tamper(engine, paper["id"], selected=None)
    finally:
        engine.dispose()
    expected = {"code": "paper_integrity_failed", "detail": "working paper integrity check failed"}
    for path in (f"/sample/{paper['id']}", f"/sample/{paper['id']}.md"):
        r = api.get(path)
        assert (r.status_code, r.json()) == (500, expected)

    # The frontend download, wired to this API in process.
    def forward(request: httpx.Request) -> httpx.Response:
        answer = api.get(request.url.path)
        return httpx.Response(answer.status_code, headers=answer.headers, content=answer.content)

    frontend = create_frontend(api_url="http://api.test", transport=httpx.MockTransport(forward))
    r = frontend.test_client().get(f"/sample/{paper['id']}.md")
    assert r.status_code == 500 and PAPER_INTEGRITY_MESSAGE in r.get_data(as_text=True)


def test_503_bodies_carry_a_stable_code(client_no_model):
    for path, payload in (("/sample", body()), ("/score", VALID)):
        r = client_no_model.post(path, json=payload)
        assert r.status_code == 503
        assert r.json() == {"code": "model_not_ready", "detail": "model not ready"}


def test_boolean_rank_in_stored_selection_is_a_snapshot_mismatch(conn_flags, holder):
    """Codex re-review of #19: a stored rank of JSON `true` must not pass as rank 1."""
    p = build_sample(D1, D2, 4, conn_flags, holder)
    stored = [dict(record) for record in p.to_dict()["selected"]]
    stored[0]["rank"] = True
    tamper(conn_flags, p.id, selected=stored)
    with pytest.raises(SnapshotMismatch):
        regenerate(p.id, conn_flags)


def test_score_changed_below_float_precision_is_a_snapshot_mismatch(conn_flags, holder):
    """Codex re-review 2 of #19: 0.x + 1e-40 reads back as the same float but is not the score."""
    p = build_sample(D1, D2, 4, conn_flags, holder)
    with conn_flags.begin() as conn:
        text = conn.execute(
            sa.select(sa.cast(db.working_papers.c.selected, sa.Text)).where(
                db.working_papers.c.id == p.id
            )
        ).scalar_one()
    first_score = repr(p.selected[0].score)
    assert first_score in text
    tampered = text.replace(first_score, first_score + "00000000000000000000000000000000000001", 1)
    with conn_flags.begin() as conn:
        conn.execute(
            sa.text("UPDATE working_papers SET selected = :s WHERE id = :i"),
            {"s": tampered, "i": p.id},
        )
    with pytest.raises(SnapshotMismatch):
        regenerate(p.id, conn_flags)
