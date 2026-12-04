"""Monitoring on Postgres, both containers (``docker-compose.ci.yml``, ``pytest -m integration``).

The jerisk side (``run_monitoring_once``, run here against the stack's Postgres with the fixture
model) prepares two windows; the stack's ``monitoring`` service (Evidently) must then write
their ``drift`` rows: a value for the measured window, none for the insufficient one.
"""

import os
import time
import uuid
from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy as sa
from conftest import FIXTURE
from test_api_integration import DATABASE_URL
from test_monitoring_metrics import fill_window

from jerisk.data.download import load_ledger
from jerisk.data.split import holdout_split, split_by_year
from jerisk.monitoring import tables
from jerisk.monitoring.flow import run_monitoring_once
from jerisk.registry import build_reference_bundle
from jerisk.training.risk_model import fit_risk_model

pytestmark = pytest.mark.integration

EVIDENTLY_TIMEOUT_S = float(os.environ.get("MONITORING_TIMEOUT_S", "120"))


@pytest.fixture(scope="module")
def engine():
    engine = sa.create_engine(DATABASE_URL)
    yield engine
    engine.dispose()


def test_windows_prepared_on_postgres_get_their_evidently_rows(engine):
    lines = load_ledger(FIXTURE)
    lines_2023, lines_2024 = split_by_year(lines)
    train, holdout, _ = holdout_split(lines_2023)
    model = fit_risk_model(train, "lgbm", "RT", {"n_estimators": 50}, seed=42)
    bundle = build_reference_bundle(train, holdout, model)
    version = str(time.time_ns())  # a version number of its own: its own reference rows

    # Windows on the 5-minute grid in the past, after every window prepared by earlier runs.
    with engine.connect() as conn:
        last = conn.execute(sa.select(sa.func.max(tables.monitoring_passes.c.window_end))).scalar()
    t0 = max(datetime(2001, 1, 1, tzinfo=UTC), last or datetime.min.replace(tzinfo=UTC))
    t0 += timedelta(minutes=5)
    run = uuid.uuid4().hex[:8]
    renamed = lines_2024.assign(posting_id=lines_2024["posting_id"].map(lambda p: f"{run}-{p}"))
    stream = [group for _, group in renamed.groupby("posting_id", sort=True)]
    fill_window(engine, stream[:300], t0, version=version, label=0)
    fill_window(engine, stream[300:340], t0 + timedelta(minutes=5), version=version)

    result = run_monitoring_once(
        engine,
        now=t0 + timedelta(minutes=11),
        load_model=lambda v: model,
        load_bundle=lambda v: bundle,
        label_delay_sec=180,
    )
    ends = [t0 + timedelta(minutes=5), t0 + timedelta(minutes=10)]
    # Traffic left by an interrupted earlier run on the same stack may add windows before t0.
    assert result.data_passes[-2:] == ends
    assert result.performance_passes[-1:] == [ends[0]]  # single class: no values

    m = tables.monitoring_metrics
    deadline = time.monotonic() + EVIDENTLY_TIMEOUT_S
    rows = []
    while time.monotonic() < deadline:
        with engine.connect() as conn:
            rows = conn.execute(
                sa.select(m.c.window_end, m.c.kind, m.c.metric, m.c.value, m.c.status).where(
                    m.c.window_end.in_(ends), m.c.kind.in_(["drift", "classification"])
                )
            ).all()
        if len(rows) == 6:
            break
        time.sleep(2)
    got = {(r.window_end, r.kind, r.metric): (r.value, r.status) for r in rows}
    measured = got[(ends[0], "drift", "drift_share")]
    assert measured[1] == "ok" and 0 <= measured[0] <= 1
    assert got[(ends[1], "drift", "drift_share")] == (None, "insufficient_data")
    assert got[(ends[0], "classification", "precision")] == (None, "single_class")
    assert len(got) == 6
