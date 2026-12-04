import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from jerisk.data.download import load_ledger
from jerisk.data.schema import TRAINING_COLUMNS, validate_ledger
from jerisk.data.split import holdout_split, split_by_year
from jerisk.features.build import entry_amounts
from jerisk.features.digits import (
    calibrate_mad_threshold,
    clean_entry_amounts,
    digit_profile_test,
    first_digit_profile,
)
from simulator import run
from simulator.drift import inject_manipulation


@pytest.fixture(scope="module")
def years():
    return split_by_year(load_ledger(Path(__file__).parent / "fixtures/ledger_sample.csv"))


@pytest.fixture(scope="module")
def population(years):
    return inject_manipulation(years[1], 0.3, np.random.default_rng(0))


def test_injected_contract_and_scenarios(years, population):
    source = years[1]
    injected = population[population.is_injected.eq(1)]
    assert set(injected.marking) == {1, 2, 3, 4}
    assert injected.label.eq(1).all()
    assert set(injected.posting_id).isdisjoint(source.posting_id)
    assert injected.posting_id.str.fullmatch(r"inj-\d+").all()
    assert injected.posting_id.nunique() == round(source.posting_id.nunique() * 0.3 / 0.7)
    validate_ledger(injected, mode="serving")
    duplicates = set()
    for _, entry in source.groupby("posting_id"):
        payload = run.score_payload(entry)
        payload.pop("posting_id")
        duplicates.add(json.dumps(payload))
    for _, entry in injected.groupby("posting_id"):
        payload = run.score_payload(entry)
        payload.pop("posting_id")
        lines = payload["lines"]
        totals = {}
        for line in lines:
            amount = Decimal(line["amount"])
            assert Decimal("0.01") <= amount <= 10000000 and amount.as_tuple().exponent == -2
            side = line["cd_flag"]
            totals[side] = totals.get(side, 0) + amount
        assert totals["C"] == totals["D"]
        scenario = entry.marking.iloc[0]
        if scenario == 3:
            assert json.dumps(payload) in duplicates
        if scenario == 4:
            assert payload["user"] not in set(source.user)
            assert entry.entered_date.dt.hour.eq(23).all()


def test_determinism_and_digit_profile(years, population):
    train, stream = years
    pd.testing.assert_frame_equal(
        population, inject_manipulation(stream, 0.3, np.random.default_rng(0))
    )
    fit, holdout, _ = holdout_split(train)
    profile = first_digit_profile(entry_amounts(fit))
    calibration, _, _ = holdout_split(holdout, frac=0.5, seed=42)
    threshold = calibrate_mad_threshold(clean_entry_amounts(calibration), profile)
    assert digit_profile_test(entry_amounts(population), profile, threshold).status == "fail"


def test_ground_truth_delay(population):
    group = population[population.posting_id.eq("inj-1")]
    sent = datetime(2026, 12, 3, 23, 59, tzinfo=UTC)
    row = run.ground_truth_row(group, sent, 180)
    assert row["released_at"] == sent + timedelta(seconds=180)
    assert row["sent_at"] == sent and row["is_injected"] == row["label"] == 1


def mock_client(monkeypatch, handler):
    client = httpx.Client
    monkeypatch.setattr(
        run.httpx,
        "Client",
        lambda **kwargs: client(transport=httpx.MockTransport(handler), **kwargs),
    )


def test_waits_for_api_with_backoff(monkeypatch):
    states = iter(["offline", "not_ready", "ready"])

    def health(request):
        assert request.url.path == "/health"
        state = next(states)
        if state == "offline":
            raise httpx.ConnectError("warming up")
        return httpx.Response(200, json={"status": state})

    mock_client(monkeypatch, health)
    sleeps = []
    monkeypatch.setattr(run.time, "sleep", sleeps.append)
    run.wait_for_api("http://api", timeout_s=10)
    assert sleeps == [1, 2]


def test_drift_control_reads_each_minute(tmp_path, monkeypatch):
    now = [0]
    monkeypatch.setattr(run.time, "monotonic", lambda: now[0])
    path = tmp_path / "drift"
    toggle = run.DriftToggle(False, path)
    assert not toggle.read()
    path.write_text("on\n")
    now[0] = 59
    assert not toggle.read()
    now[0] = 60
    assert toggle.read()
    path.write_text("off")
    now[0] = 120
    assert not toggle.read()


def test_replay_order_fields_outcomes_and_rejection(years, monkeypatch, tmp_path):
    stream = years[1]
    stream = stream[stream.posting_id.isin(stream.posting_id.unique()[:12])]
    sent = []

    def api(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ready"})
        payload = json.loads(request.content)
        assert request.url.path == "/score"
        assert (set(payload) - {"lines"}) | set(payload["lines"][0]) == set(TRAINING_COLUMNS)
        assert all(
            set(line) == {"amount", "cd_flag", "gl_account", "tax_rate"}
            for line in payload["lines"]
        )
        sent.append(payload)
        if len(sent) == 12:
            return httpx.Response(409)
        return httpx.Response(200, json={"posting_id": payload["posting_id"]})

    mock_client(monkeypatch, api)
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE ground_truth(posting_id TEXT PRIMARY KEY, label, marking, is_injected, sent_at, released_at)"
            )
        )
    with pytest.raises(httpx.HTTPStatusError):
        run.replay(stream, "http://api", 100000, False, engine=engine, control=tmp_path / "drift")
    dates = [p["posting_date"] for p in sent]
    assert dates == sorted(dates)
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT posting_id FROM ground_truth")).scalars().all()
    assert set(rows) == {p["posting_id"] for p in sent[:-1]}
