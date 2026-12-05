"""Monitoring, jerisk side (Task 9a): windows, statuses, digit test, top-K, prepared tables.

The Evidently side (drift share, precision and recall) runs in the ``monitoring`` image and is
tested by ``monitoring/tests``. Everything here runs on SQLite with a model fitted on the
fixture; no MLflow server, no Prefect server.
"""

import dataclasses
import json
import os
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import mlflow
import numpy as np
import pandas as pd
import pytest
import requests
import sqlalchemy as sa
from conftest import FIXTURE
from fixtures.make_monitoring_fixture import FIXTURE_DIR, monitoring_fixture_frames
from mlflow.exceptions import MlflowException, RestException
from prefect.client.schemas.objects import ConcurrencyLimitStrategy

from jerisk.api import db as api_db
from jerisk.data.download import load_ledger
from jerisk.data.split import holdout_split, split_by_year
from jerisk.evaluation.topk import production_k, topk_hit_rate
from jerisk.features.build import entry_amounts
from jerisk.features.digits import (
    CALIBRATION_N_WINDOWS,
    CALIBRATION_Q,
    CALIBRATION_SEED,
    CALIBRATION_WINDOW,
    calibrate_mad_threshold,
    calibration_windows,
    clean_entry_amounts,
    digit_profile_test,
)
from jerisk.monitoring import flow as flow_module
from jerisk.monitoring import tables
from jerisk.monitoring.flow import (
    UNKNOWN_MODEL_VERSION,
    Unavailable,
    _is_transient,
    check_holdout_identity,
    load_calibration_holdout,
    load_scoring_model,
    load_version_bundle,
    run_monitoring_once,
)
from jerisk.monitoring.metrics import (
    MAX_CATEGORIES,
    MIN_ENTRIES,
    Window,
    WindowData,
    compute_data_metrics,
    compute_performance_metrics,
    entry_lines,
    feature_kinds,
    load_window,
    performance_ready,
    scoring_version,
    tumbling_windows,
    window_features,
)
from jerisk.registry import (
    PACKAGE_DIR,
    build_reference_bundle,
    calibration_half,
    code_digest,
    register_and_promote,
)
from jerisk.training.risk_model import fit_risk_model

T0 = datetime(2026, 12, 4, 10, 0, tzinfo=UTC)  # a window boundary (5-minute grid)
LABEL_DELAY = 180


# --- fixtures -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def parts():
    train, holdout, _ = holdout_split(split_by_year(load_ledger(FIXTURE))[0])
    return train, holdout


@pytest.fixture(scope="module")
def model(parts):
    return fit_risk_model(parts[0], "lgbm", "RT", {"n_estimators": 50}, seed=42)


@pytest.fixture(scope="module")
def bundle(parts, model):
    return build_reference_bundle(parts[0], parts[1], model)


@pytest.fixture(scope="module")
def stream():
    """The 2024 fixture entries, one DataFrame of lines per entry, in posting-id order."""
    lines = split_by_year(load_ledger(FIXTURE))[1]
    return [group for _, group in lines.groupby("posting_id", sort=True)]


@pytest.fixture
def engine(tmp_path):
    engine = sa.create_engine(f"sqlite:///{tmp_path}/monitoring.db")
    tables.create_schema(engine)
    yield engine
    engine.dispose()


def stored_entry(lines: pd.DataFrame) -> tuple[dict, list[dict]]:
    """An entry as the API stores it (``jerisk.api.main.entry_record``): ISO dates, JSON lines."""
    first = lines.iloc[0]
    header = {
        "posting_id": first.posting_id,
        "posting_date": first.posting_date.date().isoformat(),
        "document_date": first.document_date.date().isoformat(),
        "entered_date": first.entered_date.isoformat(),
        "user": first.user,
        "text": "" if pd.isna(first.text) else first.text,
    }
    rows = [
        {
            "gl_account": int(r.gl_account),
            "amount": float(r.amount),
            "cd_flag": r.cd_flag,
            "tax_rate": float(r.tax_rate) + 0.0,
        }
        for r in lines.itertuples()
    ]
    return header, rows


def score(engine, entry: pd.DataFrame, at: datetime, version="1", value=0.1, label=None):
    """Store ``entry`` (once) and a prediction scored at ``at``; optionally its ground truth."""
    header, rows = stored_entry(entry)
    posting_id = header["posting_id"]
    with engine.begin() as conn:
        exists = conn.execute(
            sa.select(api_db.scored_entries.c.posting_id).where(
                api_db.scored_entries.c.posting_id == posting_id
            )
        ).first()
        if exists is None:
            conn.execute(
                api_db.scored_entries.insert(),
                {"posting_id": posting_id, "header": header, "lines": rows, "received_at": at},
            )
        conn.execute(
            api_db.predictions.insert(),
            {
                "posting_id": posting_id,
                "scored_at": at,
                "model_version": version,
                "score": value,
                "latency_ms": 1.0,
            },
        )
        if label is not None:
            conn.execute(
                tables.ground_truth.insert(),
                {
                    "posting_id": posting_id,
                    "label": label,
                    "marking": 0,
                    "is_injected": 0,
                    "sent_at": at,
                    "released_at": at + timedelta(seconds=LABEL_DELAY),
                },
            )
    return posting_id


def fill_window(engine, entries, start: datetime, **kwargs) -> list[str]:
    """Score ``entries`` spread over the 5-minute window that starts at ``start``."""
    step = 290 / max(len(entries), 1)
    return [
        score(engine, e, start + timedelta(seconds=i * step), **kwargs)
        for i, e in enumerate(entries)
    ]


def window_data(engine, start: datetime, now: datetime) -> WindowData:
    (window,) = [w for w in tumbling_windows_at(engine, now) if w.start == start]
    with engine.connect() as conn:
        return load_window(conn, window, now)


def tumbling_windows_at(engine, now):
    with engine.connect() as conn:
        return tumbling_windows(conn, now=now)


def entries_frame(n: int, labels=None, scores=None) -> WindowData:
    """A performance-pass window built in memory: ``n`` entries, scores and labels given."""
    labels = list(labels) if labels is not None else [pd.NA] * n
    scores = list(scores) if scores is not None else list(np.linspace(0, 1, n))
    entries = pd.DataFrame(
        {
            "posting_id": [f"p{i}" for i in range(n)],
            "score": scores,
            "label": pd.array(labels, dtype="Int64"),
        }
    )
    return WindowData(Window(T0, T0 + timedelta(minutes=5), n), entries)


# --- windows --------------------------------------------------------------------------------


def test_windows_are_disjoint(engine, stream):
    for i in range(3):
        fill_window(engine, stream[i * 10 : i * 10 + 10], T0 + timedelta(minutes=5 * i))
    ws = tumbling_windows_at(engine, now=T0 + timedelta(minutes=16))
    assert [w.start for w in ws] == [T0, T0 + timedelta(minutes=5), T0 + timedelta(minutes=10)]
    assert all(w.end - w.start == timedelta(minutes=5) for w in ws)
    assert all(a.end <= b.start for a, b in pairwise(ws))
    assert [w.n_entries for w in ws] == [10, 10, 10]


def test_open_window_is_not_listed(engine, stream):
    fill_window(engine, stream[:10], T0)
    assert tumbling_windows_at(engine, now=T0 + timedelta(minutes=4)) == []
    assert len(tumbling_windows_at(engine, now=T0 + timedelta(minutes=6))) == 1


def test_rescored_entry_counts_in_each_window_at_its_latest_scoring_there(engine, stream):
    first = score(engine, stream[0], T0 + timedelta(seconds=10))
    score(engine, stream[0], T0 + timedelta(seconds=40), value=0.5)  # same window: latest wins
    score(engine, stream[1], T0 + timedelta(seconds=20))
    score(engine, stream[0], T0 + timedelta(minutes=6), value=0.9)  # re-sent: next window too
    ws = tumbling_windows_at(engine, now=T0 + timedelta(minutes=11))
    assert [(w.start, w.n_entries) for w in ws] == [(T0, 2), (T0 + timedelta(minutes=5), 1)]
    early = window_data(engine, T0, T0 + timedelta(minutes=11))
    assert dict(zip(early.entries.posting_id, early.entries.score))[first] == 0.5
    late = window_data(engine, T0 + timedelta(minutes=5), T0 + timedelta(minutes=11))
    assert late.entries.posting_id.tolist() == [first]
    assert late.entries.score.tolist() == [0.9]


def _prepared(engine) -> dict:
    """Every prepared window: its pass statuses and its (posting_id, score) rows."""
    out = {}
    for r in _rows(engine, tables.monitoring_passes):
        out.setdefault(r["window_end"].replace(tzinfo=UTC), {})[r["kind"]] = r["status"]
    for r in _rows(engine, tables.monitoring_window_rows):
        rows = out[r["window_end"].replace(tzinfo=UTC)].setdefault("rows", set())
        rows.add((r["posting_id"], r["score"]))
    return out


def test_scheduled_and_catch_up_runs_prepare_the_same_windows(tmp_path, stream, run_once):
    """Codex's case: an entry scored at 10:00 and re-scored at 10:06, on identical history."""
    engines = {}
    for name in ("scheduled", "catch_up"):
        engines[name] = sa.create_engine(f"sqlite:///{tmp_path}/{name}.db")
        tables.create_schema(engines[name])

    def first_window(engine):
        fill_window(engine, stream[:300], T0, label=0)

    def later_traffic(engine):
        score(engine, stream[0], T0 + timedelta(minutes=6), value=0.9)
        fill_window(engine, stream[300:310], T0 + timedelta(minutes=5, seconds=30))

    scheduled, catch_up = engines["scheduled"], engines["catch_up"]
    first_window(scheduled)  # the scheduled run sees the history as it grows
    run_once(scheduled, T0 + timedelta(minutes=5, seconds=30))
    later_traffic(scheduled)
    run_once(scheduled, T0 + timedelta(minutes=10, seconds=30))
    first_window(catch_up)  # the catch-up run sees all of it at once
    later_traffic(catch_up)
    run_once(catch_up, T0 + timedelta(minutes=10, seconds=30))
    assert _prepared(scheduled) == _prepared(catch_up)
    windows = _prepared(catch_up)
    rescored = stream[0]["posting_id"].iloc[0]
    assert sorted(windows) == [T0 + timedelta(minutes=5), T0 + timedelta(minutes=10)]
    assert all(rescored in {pid for pid, _ in w["rows"]} for w in windows.values())
    for engine in engines.values():
        engine.dispose()


def test_window_entries_never_carry_the_injection_flag(engine, stream):
    fill_window(engine, stream[:5], T0, label=1)
    data = window_data(engine, T0, T0 + timedelta(hours=1))
    assert "is_injected" not in data.entries.columns
    assert "marking" not in data.entries.columns


def test_scoring_version_is_the_majority_then_the_latest():
    assert scoring_version(pd.Series(["2", "2", "3"])) == "2"
    assert scoring_version(pd.Series(["2", "3", "10", "10", "3"])) == "10"
    assert scoring_version(pd.Series(["9", "10"])) == "10"


# --- data pass ------------------------------------------------------------------------------


def test_small_window_insufficient(engine, stream, bundle):
    fill_window(engine, stream[:40], T0)
    m = compute_data_metrics(window_data(engine, T0, T0 + timedelta(minutes=6)), bundle)
    assert m.n_entries == 40
    assert m.drift_status == "insufficient_data"
    assert m.digit.status == "insufficient_data" and m.digit.mad is None


def test_window_of_300_entries_is_measured(engine, stream, bundle):
    ids = fill_window(engine, stream[:MIN_ENTRIES], T0)
    data = window_data(engine, T0, T0 + timedelta(minutes=6))
    m = compute_data_metrics(data, bundle, bundle.mad_threshold)
    assert m.n_entries == MIN_ENTRIES and m.drift_status == "ok"
    amounts = entry_amounts(entry_lines(data.entries)).loc[ids]
    expected = digit_profile_test(amounts, bundle.digit_profile, bundle.mad_threshold)
    assert m.digit == expected and m.digit.status in ("pass", "fail")


def test_window_features_use_the_scoring_models_reference(engine, stream, model, parts):
    fill_window(engine, stream[:20], T0)
    data = window_data(engine, T0, T0 + timedelta(minutes=6))
    features = window_features(data.entries, model)
    assert list(features.columns) == model.feature_columns
    lines = pd.concat(stream[:20])
    expected = model.features(lines)
    pd.testing.assert_frame_equal(features, expected, check_dtype=False, check_index_type=False)


def test_feature_kinds_split_discrete_codes_from_magnitudes(bundle):
    reference = bundle.reference_features
    numerical, categorical = feature_kinds(reference)
    assert set(numerical) | set(categorical) == set(reference.columns)
    assert not set(numerical) & set(categorical)
    assert {"first_digit", "user_unknown", "tax_rate_max", "n_lines"} <= set(categorical)
    assert {"amount_total", "amount_pct_in_account", "posting_hour"} <= set(numerical)
    assert all(reference[c].nunique() > MAX_CATEGORIES for c in numerical)


# --- performance pass -----------------------------------------------------------------------


def test_performance_waits_for_mature_labels():
    window = Window(T0, T0 + timedelta(minutes=5), 400)
    assert not performance_ready(window, now=window.end + timedelta(seconds=30))
    ready_at = window.end + timedelta(seconds=LABEL_DELAY + 60)
    assert not performance_ready(window, now=ready_at - timedelta(seconds=1))
    assert performance_ready(window, now=ready_at)


def test_performance_counts_released_only(engine, stream):
    ids = fill_window(engine, stream[:20], T0, label=0)
    now = T0 + timedelta(seconds=LABEL_DELAY) + timedelta(seconds=150)  # part released
    data = window_data(engine, T0, now)
    with engine.connect() as conn:
        released = conn.execute(
            sa.select(sa.func.count()).where(
                tables.ground_truth.c.posting_id.in_(ids),
                tables.ground_truth.c.released_at <= now,
            )
        ).scalar_one()
    assert 0 < released < 20 and data.released_count == released
    m = compute_performance_metrics(data)
    assert m.labelled_entries == data.released_count
    assert m.label_coverage == pytest.approx(released / 20)


def test_single_class_window():
    m = compute_performance_metrics(entries_frame(400, labels=[0] * 400))
    assert m.perf_status == "single_class" and m.topk_hit_rate is None


def test_too_few_labels_are_insufficient():
    labels = [1, 0] * 100 + [pd.NA] * 200
    m = compute_performance_metrics(entries_frame(400, labels=labels))
    assert m.labelled_entries == 200 and m.perf_status == "insufficient_data"
    assert m.topk_hit_rate is None


def test_topk_hit_rate_uses_the_production_budget():
    rng = np.random.default_rng(0)
    labels = (rng.random(500) < 0.05).astype(int)
    scores = rng.random(500)
    m = compute_performance_metrics(entries_frame(500, labels=labels, scores=scores))
    s = pd.Series(scores, index=[f"p{i}" for i in range(500)])
    y = pd.Series(labels, index=s.index)
    assert m.perf_status == "ok" and m.k == production_k(500) == 5
    assert m.topk_hit_rate == pytest.approx(topk_hit_rate(s, y, 5))


# --- the flow: prepared tables, write once --------------------------------------------------


def _rows(engine, table, **where):
    with engine.connect() as conn:
        query = sa.select(table)
        for column, value in where.items():
            query = query.where(table.c[column] == value)
        return conn.execute(query).mappings().all()


def no_submission(event_id: int) -> None:
    """``submit_training`` for tests that must never start a training deployment."""
    pytest.fail(f"unexpected training submission for retraining event {event_id}")


@pytest.fixture
def run_once(model, bundle, parts):
    """``run_monitoring_once`` with the fixture model, bundle and holdout for every version."""

    def run(engine, now, **loaders):
        defaults = {
            "load_model": lambda version: model,
            "load_bundle": lambda version: bundle,
            "load_holdout": lambda version: parts[1],
            "submit_training": no_submission,
        }
        return run_monitoring_once(
            engine, now=now, label_delay_sec=LABEL_DELAY, **{**defaults, **loaders}
        )

    return run


def test_data_pass_prepares_window_reference_and_metrics(engine, stream, run_once, bundle):
    ids = fill_window(engine, stream[:MIN_ENTRIES], T0, label=0)
    fill_window(engine, stream[MIN_ENTRIES : MIN_ENTRIES + 40], T0 + timedelta(minutes=5))
    result = run_once(engine, T0 + timedelta(minutes=11))
    assert result.data_passes == [T0 + timedelta(minutes=5), T0 + timedelta(minutes=10)]
    # The first window is mature at 10:09 (end + delay + 60 s); the second is not yet.
    assert result.performance_passes == [T0 + timedelta(minutes=5)]

    passes = {
        r["window_end"].replace(tzinfo=UTC): r
        for r in _rows(engine, tables.monitoring_passes, kind="data")
    }
    assert {k: (r["kind"], r["status"], r["n_entries"]) for k, r in passes.items()} == {
        T0 + timedelta(minutes=5): ("data", "ok", MIN_ENTRIES),
        T0 + timedelta(minutes=10): ("data", "insufficient_data", 40),
    }
    assert {r["model_version"] for r in passes.values()} == {"1"}

    rows = _rows(engine, tables.monitoring_window_rows)
    first = [r for r in rows if r["window_end"].replace(tzinfo=UTC) == T0 + timedelta(minutes=5)]
    assert sorted(r["posting_id"] for r in first) == sorted(ids)
    assert set(first[0]["features"]) == set(bundle.reference_features.columns)

    (reference,) = _rows(engine, tables.monitoring_references)
    assert reference["model_version"] == "1"
    columns = set(reference["numerical_columns"]) | set(reference["categorical_columns"])
    assert columns == set(bundle.reference_features.columns)
    assert len(_rows(engine, tables.monitoring_reference_rows)) == len(bundle.reference_features)

    metrics = {
        (r["window_end"].replace(tzinfo=UTC), r["kind"], r["metric"]): r
        for r in _rows(engine, tables.monitoring_metrics)
    }
    ok = metrics[(T0 + timedelta(minutes=5), "data", "digit_mad")]
    assert ok["status"] in ("pass", "fail") and ok["value"] is not None
    assert ok["details"]["model_version"] == "1"
    small = metrics[(T0 + timedelta(minutes=10), "data", "digit_mad")]
    assert small["status"] == "insufficient_data" and small["value"] is None
    n = metrics[(T0 + timedelta(minutes=10), "data", "n_entries")]
    assert n["status"] == "insufficient_data" and n["value"] == 40


def test_each_pass_is_written_once(engine, stream, run_once):
    fill_window(engine, stream[:50], T0, label=1)
    assert run_once(engine, T0 + timedelta(minutes=6)).data_passes == [T0 + timedelta(minutes=5)]
    before = len(_rows(engine, tables.monitoring_metrics))
    again = run_once(engine, T0 + timedelta(minutes=7))
    assert again.data_passes == [] and len(_rows(engine, tables.monitoring_metrics)) == before

    mature = T0 + timedelta(minutes=5, seconds=LABEL_DELAY + 60)
    assert run_once(engine, mature).performance_passes == [T0 + timedelta(minutes=5)]
    assert run_once(engine, mature + timedelta(minutes=1)).performance_passes == []
    kinds = sorted(r["kind"] for r in _rows(engine, tables.monitoring_passes))
    assert kinds == ["data", "performance"]


def test_performance_pass_writes_nothing_before_maturity(engine, stream, run_once):
    fill_window(engine, stream[:50], T0, label=0)
    run_once(engine, T0 + timedelta(minutes=6))
    not_yet = T0 + timedelta(minutes=5, seconds=LABEL_DELAY + 59)
    assert run_once(engine, not_yet).performance_passes == []
    assert _rows(engine, tables.monitoring_passes, kind="performance") == []
    assert _rows(engine, tables.monitoring_window_labels) == []
    assert _rows(engine, tables.monitoring_metrics, kind="performance") == []


def test_performance_pass_uses_the_data_pass_entries(engine, stream, run_once):
    ids = fill_window(engine, stream[:MIN_ENTRIES], T0, label=0)
    run_once(engine, T0 + timedelta(minutes=6))
    # Re-scored after the data pass: it stays in the prepared window it was measured in.
    score(engine, stream[0], T0 + timedelta(minutes=7), value=0.99)
    mature = T0 + timedelta(minutes=5, seconds=LABEL_DELAY + 60)
    run_once(engine, mature)
    labels = _rows(engine, tables.monitoring_window_labels)
    assert sorted(r["posting_id"] for r in labels) == sorted(ids)
    (status,) = _rows(engine, tables.monitoring_passes, kind="performance")
    assert status["status"] == "single_class" and status["n_entries"] == MIN_ENTRIES
    metrics = {r["metric"]: r for r in _rows(engine, tables.monitoring_metrics, kind="performance")}
    assert metrics["labelled_entries"]["value"] == MIN_ENTRIES
    assert metrics["label_coverage"]["value"] == pytest.approx(1.0)
    assert metrics["topk_hit_rate"]["value"] is None
    assert {m["status"] for m in metrics.values()} == {"single_class"}


def test_window_scored_by_two_versions_uses_the_majority_reference(
    engine, stream, run_once, bundle
):
    fill_window(engine, stream[:180], T0, version="1")
    fill_window(engine, stream[180:300], T0 + timedelta(seconds=1), version="2")
    asked = []

    def load_bundle(version):
        asked.append(version)
        return bundle

    run_once(engine, T0 + timedelta(minutes=6), load_bundle=load_bundle)
    assert asked == ["1"]
    (data_pass,) = _rows(engine, tables.monitoring_passes)
    assert data_pass["model_version"] == "1"
    (n,) = _rows(engine, tables.monitoring_metrics, metric="n_entries")
    assert n["details"]["versions"] == {"1": 180, "2": 120}


# --- loading the scoring model --------------------------------------------------------------


@pytest.fixture
def registry(tmp_path, monkeypatch, parts, model, bundle):
    """SQLite registry holding ``model`` as version 1 of ``je-risk``, as training registers it."""
    from jerisk.data.split import entry_ids_hash
    from jerisk.registry import packaged_hit_rate

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.setenv("JERISK_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.chdir(tmp_path)
    holdout = parts[1]
    mlflow.set_experiment("monitoring-tests")
    with mlflow.start_run() as run:
        mlflow.set_tags({"holdout_hash": entry_ids_hash(holdout["posting_id"]), "leaky": "false"})
        mlflow.log_params({"family": "lgbm", "tiers": "RT"})
        mlflow.log_metric(
            "holdout_topk_hit_rate", packaged_hit_rate(model.predict(None, holdout), holdout)
        )
    version, _promoted, _reason = register_and_promote(
        run.info.run_id, model, bundle, holdout, random_rate=0.0
    )
    return version, run.info.run_id


def test_scoring_model_is_loaded_with_its_own_reference(registry, model):
    version, _run_id = registry
    loaded = load_scoring_model(version)
    assert loaded.reference_json == model.reference_json
    assert loaded.feature_columns == model.feature_columns


def test_scoring_model_built_from_other_code_is_refused(registry):
    version, run_id = registry
    mlflow.MlflowClient().set_tag(run_id, "code_digest", "0" * 64)
    assert code_digest(PACKAGE_DIR) != "0" * 64
    with pytest.raises(Unavailable) as refused:
        load_scoring_model(version)
    assert refused.value.code == "code_digest_mismatch"


def test_missing_model_version_is_unavailable(registry):
    with pytest.raises(Unavailable) as missing:
        load_scoring_model("999")
    assert missing.value.code == "model_missing"
    with pytest.raises(Unavailable) as missing_bundle:
        load_version_bundle("999")
    assert missing_bundle.value.code == "model_missing"


def test_holdout_of_another_population_is_unavailable(registry, parts):
    version, _run_id = registry
    pd.testing.assert_frame_equal(load_calibration_holdout(version, FIXTURE), parts[1])
    other = parts[1][parts[1]["posting_id"] != parts[1]["posting_id"].iloc[0]]
    with pytest.raises(Unavailable) as mismatch:
        check_holdout_identity(version, other)
    assert mismatch.value.code == "holdout_mismatch"


# --- the Evidently fixture is generated from this code --------------------------------------


def test_committed_evidently_fixture_matches_the_generator():
    """``monitoring/tests/fixtures`` is what ``make_monitoring_fixture.py`` writes today."""
    frames, kinds, windows = monitoring_fixture_frames()
    committed = json.loads((FIXTURE_DIR / "columns.json").read_text())
    assert committed == kinds
    assert json.loads((FIXTURE_DIR / "calibration_windows.json").read_text()) == windows
    for name, frame in frames.items():
        stored = pd.read_csv(FIXTURE_DIR / f"{name}.csv")
        pd.testing.assert_frame_equal(stored, frame.reset_index(drop=True), check_dtype=False)


# --- the runner: training one at a time, monitoring every two minutes -----------------------


def test_runner_serves_training_alone_and_monitoring_every_two_minutes(monkeypatch):
    from jerisk import flows_runner

    monkeypatch.setenv("TRAINING_TRIALS", "7")
    training, monitoring = flows_runner.deployments()
    assert (training.flow_name, training.name) == ("training_flow", "training")
    assert training.parameters == {"n_trials": 7}
    assert training.concurrency_limit == 1 and training.schedules == []
    assert (monitoring.flow_name, monitoring.name) == ("monitoring_flow", "monitoring")
    assert monitoring.concurrency_limit == 1
    assert monitoring.concurrency_options.collision_strategy == ConcurrencyLimitStrategy.CANCEL_NEW
    assert training.concurrency_options is None  # training runs queue (ENQUEUE, the default)
    (schedule,) = monitoring.schedules
    assert schedule.schedule.interval == timedelta(minutes=2)


def test_applied_deployments_keep_their_limits(prefect_harness):
    """The server stores each deployment limit as a concurrency limit of 1."""
    import asyncio

    from prefect.client.orchestration import get_client

    from jerisk import flows_runner

    ids = [deployment.apply() for deployment in flows_runner.deployments()]

    async def read():
        async with get_client() as client:
            return [await client.read_deployment(i) for i in ids]

    training, monitoring = asyncio.run(read())
    assert training.global_concurrency_limit.limit == 1 and training.schedules == []
    assert monitoring.global_concurrency_limit.limit == 1
    assert monitoring.concurrency_options.collision_strategy == ConcurrencyLimitStrategy.CANCEL_NEW
    assert [s.schedule.interval for s in monitoring.schedules] == [timedelta(minutes=2)]


# --- review fix 1: a window that cannot be computed for good is written "unavailable" -------


def _passes(engine, kind="data"):
    return {
        r["window_end"].replace(tzinfo=UTC): r
        for r in _rows(engine, tables.monitoring_passes, kind=kind)
    }


def failing_model(model, failing_version, error):
    def load(version):
        if version == failing_version:
            raise error
        return model

    return load


@pytest.mark.parametrize("code", ["model_missing", "code_digest_mismatch", "bundle_missing"])
def test_unavailable_window_is_recorded_and_the_cursor_moves_on(
    engine, stream, run_once, model, code
):
    # 300 entries each: a smaller window is insufficient_data without loading any model.
    fill_window(engine, stream[:300], T0, version="1", label=0)
    fill_window(engine, stream[300:600], T0 + timedelta(minutes=5), version="2", label=0)
    mature = T0 + timedelta(minutes=10, seconds=LABEL_DELAY + 60)
    result = run_once(engine, mature, load_model=failing_model(model, "1", Unavailable(code)))
    first, second = T0 + timedelta(minutes=5), T0 + timedelta(minutes=10)
    assert result.data_passes == [first, second]
    data = _passes(engine)
    assert (data[first]["status"], data[first]["details"]) == ("unavailable", {"reason": code})
    assert data[first]["model_version"] == "1" and data[first]["n_entries"] == 300
    assert data[second]["status"] == "ok"
    assert _rows(engine, tables.monitoring_window_rows, window_end=first) == []
    metrics = {
        r["metric"]: r
        for r in _rows(engine, tables.monitoring_metrics, window_end=first, kind="data")
    }
    assert {m: (r["value"], r["status"]) for m, r in metrics.items() if m != "n_entries"} == {
        "digit_mad": (None, "unavailable")
    }
    assert metrics["n_entries"]["details"]["reason"] == code
    # The performance loop is reached; an unavailable data pass gives an unavailable one.
    performance = _passes(engine, "performance")
    assert result.performance_passes == [first, second]
    assert performance[first]["status"] == "unavailable"
    assert performance[first]["details"] == {"reason": "data_pass_unavailable"}
    assert performance[second]["status"] == "single_class"


def test_reference_of_other_columns_is_unavailable(engine, stream, run_once, bundle):
    fill_window(engine, stream[:300], T0)
    narrow = dataclasses.replace(
        bundle, reference_features=bundle.reference_features.drop(columns=["amount_log"])
    )
    run_once(engine, T0 + timedelta(minutes=6), load_bundle=lambda version: narrow)
    (data,) = _passes(engine).values()
    assert data["status"] == "unavailable" and data["details"] == {"reason": "reference_mismatch"}
    assert _rows(engine, tables.monitoring_references) == []


def test_unscorable_stored_entry_makes_its_window_unavailable(engine, stream, run_once):
    fill_window(engine, stream[:300], T0)
    with engine.begin() as conn:
        posting_id = conn.execute(sa.select(api_db.scored_entries.c.posting_id).limit(1)).scalar()
        _header, lines = stored_entry(stream[0])
        bad = [{**line, "cd_flag": "X"} for line in lines]
        conn.execute(
            api_db.scored_entries.update()
            .where(api_db.scored_entries.c.posting_id == posting_id)
            .values(lines=bad)
        )
    run_once(engine, T0 + timedelta(minutes=6))
    (data,) = _passes(engine).values()
    assert data["status"] == "unavailable" and data["details"] == {"reason": "features_unavailable"}


def test_transient_failure_retries_later_windows_and_keeps_the_performance_loop(
    engine, stream, run_once, model
):
    fill_window(engine, stream[:30], T0, version="1", label=0)
    run_once(engine, T0 + timedelta(minutes=6))  # first window prepared
    fill_window(engine, stream[30:330], T0 + timedelta(minutes=5), version="2", label=0)
    fill_window(engine, stream[330:360], T0 + timedelta(minutes=10), version="1", label=0)
    down = sa.exc.OperationalError("SELECT 1", {}, ConnectionError("connection refused"))
    now = T0 + timedelta(minutes=10, seconds=30)  # window 2 closed, window 1's labels mature
    result = run_once(engine, now, load_model=failing_model(model, "2", down))
    assert result.data_passes == []  # stopped at the failing window, nothing marked
    assert result.performance_passes == [T0 + timedelta(minutes=5)]
    assert set(_passes(engine)) == {T0 + timedelta(minutes=5)}
    retry = run_once(engine, T0 + timedelta(minutes=16))
    assert retry.data_passes == [T0 + timedelta(minutes=10), T0 + timedelta(minutes=15)]
    assert [r["status"] for _, r in sorted(_passes(engine).items())] == [
        "insufficient_data",
        "ok",
        "insufficient_data",
    ]


def test_permanent_error_is_unavailable_once_and_later_windows_continue(
    engine, stream, run_once, model
):
    """PR #20 round 5: an error that is neither transient nor ``Unavailable`` is written once
    as ``processing_failed``; the next window (a healthy version) is prepared in the same run,
    which then ends Failed (follow-up 2, R3); the next run neither retries nor fails."""
    fill_window(engine, stream[:300], T0, version="2", label=0)
    fill_window(engine, stream[300:600], T0 + timedelta(minutes=5), version="1", label=0)
    calls = []

    def load(version):
        calls.append(version)
        if version == "2":
            raise KeyError("bug")
        return model

    first, second = T0 + timedelta(minutes=5), T0 + timedelta(minutes=10)
    with pytest.raises(KeyError):
        run_once(engine, T0 + timedelta(minutes=11), load_model=load)
    data = _passes(engine)
    assert set(data) == {first, second}
    assert (data[first]["status"], data[first]["details"]) == (
        "unavailable",
        {"reason": "processing_failed"},
    )
    assert data[second]["status"] == "ok"
    retry = run_once(engine, T0 + timedelta(minutes=12), load_model=load)
    assert retry.data_passes == [] and calls == ["2", "1"]


def test_reserved_model_version_never_collides_with_a_registry_version():
    # Registered versions are integers written as strings (str(register_model(...).version)),
    # and scoring_version refuses anything else, so the reserved value is never a real version.
    assert not UNKNOWN_MODEL_VERSION.isdecimal()
    with pytest.raises(ValueError):
        scoring_version(pd.Series([UNKNOWN_MODEL_VERSION]))


@pytest.mark.parametrize("target", ["load_window", "scoring_version"])
def test_error_before_the_scoring_version_is_known_is_unavailable_once(
    engine, stream, monkeypatch, model, bundle, parts, target
):
    """Follow-up of round 5: a permanent error before the scoring version exists is written
    once under the reserved version, with no model loaded; the next window is prepared and the
    failed window is never retried."""
    fill_window(engine, stream[:300], T0, version="1", label=0)
    fill_window(engine, stream[300:600], T0 + timedelta(minutes=5), version="1", label=0)
    first, second = T0 + timedelta(minutes=5), T0 + timedelta(minutes=10)
    real = getattr(flow_module, target)
    calls = []

    def first_call_fails(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise KeyError("bug")
        return real(*args, **kwargs)

    monkeypatch.setattr(flow_module, target, first_call_fails)
    loaded = []

    def load_model(version):
        loaded.append(version)
        return model

    mature = second + timedelta(seconds=LABEL_DELAY + 60)
    with pytest.raises(KeyError):  # follow-up 2 (R3): the run ends Failed
        run_monitoring_once(
            engine,
            now=mature,
            load_model=load_model,
            load_bundle=lambda version: bundle,
            load_holdout=lambda version: parts[1],
            label_delay_sec=LABEL_DELAY,
            submit_training=no_submission,
        )
    data = _passes(engine)
    assert set(data) == {first, second}
    assert (data[first]["status"], data[first]["model_version"], data[first]["details"]) == (
        "unavailable",
        UNKNOWN_MODEL_VERSION,
        {"reason": "window_load_failed"},
    )
    assert data[first]["n_entries"] == 300
    assert data[second]["status"] == "ok" and loaded == ["1"]
    performance = _passes(engine, "performance")
    assert performance[first]["status"] == "unavailable"
    assert performance[first]["model_version"] == UNKNOWN_MODEL_VERSION
    assert performance[first]["details"] == {"reason": "data_pass_unavailable"}
    unknown = _rows(engine, tables.monitoring_references, model_version=UNKNOWN_MODEL_VERSION)
    assert unknown == []
    loaders = dict.fromkeys(("load_model", "load_bundle", "load_holdout"), never_called)
    retry = run_monitoring_once(
        engine,
        now=mature + timedelta(minutes=1),
        label_delay_sec=LABEL_DELAY,
        submit_training=no_submission,
        **loaders,
    )
    assert retry.data_passes == [] and retry.performance_passes == []


def test_permanent_performance_error_is_unavailable_once(engine, stream, run_once, monkeypatch):
    fill_window(engine, stream[:300], T0, label=0)
    run_once(engine, T0 + timedelta(minutes=6))

    def broken(window):
        raise KeyError("bug")

    monkeypatch.setattr("jerisk.monitoring.flow.compute_performance_metrics", broken)
    mature = T0 + timedelta(minutes=5, seconds=LABEL_DELAY + 60)
    with pytest.raises(KeyError):  # follow-up 2 (R3): the run ends Failed
        run_once(engine, mature)
    (performance,) = _passes(engine, "performance").values()
    assert (performance["status"], performance["details"]) == (
        "unavailable",
        {"reason": "processing_failed"},
    )
    assert run_once(engine, mature + timedelta(minutes=1)).performance_passes == []


def test_permanent_calibration_error_keeps_the_window_measured(engine, stream, run_once):
    fill_window(engine, stream[:300], T0)

    def broken(version):
        raise KeyError("bug")

    with pytest.raises(KeyError):  # follow-up 2 (R3): the run ends Failed
        run_once(engine, T0 + timedelta(minutes=6), load_holdout=broken)
    (calibration,) = _rows(engine, tables.monitoring_calibrations)
    assert calibration["status"] == "unavailable"
    assert calibration["details"] == {"reason": "processing_failed"}
    (data,) = _passes(engine).values()
    assert data["status"] == "ok"
    assert run_once(engine, T0 + timedelta(minutes=7)).data_passes == []


# --- review fix 2: normal windows to calibrate the drift-share threshold --------------------


def test_calibration_windows_are_prepared_once_per_version(engine, stream, run_once, parts, model):
    fill_window(engine, stream[:300], T0)
    fill_window(engine, stream[300:600], T0 + timedelta(minutes=5))
    run_once(engine, T0 + timedelta(minutes=6))
    run_once(engine, T0 + timedelta(minutes=11))
    (calibration,) = _rows(engine, tables.monitoring_calibrations)
    population = clean_entry_amounts(calibration_half(parts[1])).index
    assert {
        k: calibration[k]
        for k in (
            "model_version",
            "status",
            "q",
            "n_windows",
            "window_size",
            "seed",
            "n_population",
        )
    } == {
        "model_version": "1",
        "status": "ok",
        "q": CALIBRATION_Q,
        "n_windows": CALIBRATION_N_WINDOWS,
        "window_size": CALIBRATION_WINDOW,
        "seed": CALIBRATION_SEED,
        "n_population": len(population),
    }
    assert (CALIBRATION_Q, CALIBRATION_N_WINDOWS, CALIBRATION_WINDOW, CALIBRATION_SEED) == (
        0.99,
        200,
        300,
        0,
    )
    rows = _rows(engine, tables.monitoring_calibration_rows)
    assert sorted(r["posting_id"] for r in rows) == sorted(population)
    features = model.features(
        calibration_half(parts[1]).loc[lambda d: d.posting_id.isin(population)]
    )
    stored = {r["posting_id"]: r["features"] for r in rows}
    some = population[0]
    assert stored[some] == pytest.approx(features.loc[some].to_dict())
    windows = sorted(
        _rows(engine, tables.monitoring_calibration_windows), key=lambda r: r["window_index"]
    )
    # The same draws as the MAD threshold's calibration windows, over the same population.
    expected = calibration_windows(np.asarray(population, dtype=object))
    assert [r["posting_ids"] for r in windows] == [list(w) for w in expected]


def test_calibration_on_another_holdout_is_unavailable_but_the_window_is_measured(
    engine, stream, run_once
):
    fill_window(engine, stream[:300], T0)

    def other_population(version):
        raise Unavailable("holdout_mismatch")

    run_once(engine, T0 + timedelta(minutes=6), load_holdout=other_population)
    (calibration,) = _rows(engine, tables.monitoring_calibrations)
    assert calibration["status"] == "unavailable"
    assert calibration["details"] == {"reason": "holdout_mismatch"}
    assert _rows(engine, tables.monitoring_calibration_windows) == []
    (data,) = _passes(engine).values()
    assert data["status"] == "ok"


def _mlflow_unreachable() -> Exception:
    """What MLflow raises when its server is down: an MlflowException over a requests error."""
    from mlflow.exceptions import MlflowException

    try:
        try:
            raise requests.exceptions.ConnectionError("connection refused")
        except requests.exceptions.ConnectionError as e:  # as mlflow/utils/rest_utils.py
            raise MlflowException(f"API request failed with exception {e}")
    except MlflowException as wrapped:
        return wrapped


def _raised_while_handling(outer: Exception, inner: Exception) -> Exception:
    try:
        try:
            raise inner
        except type(inner):
            raise outer  # the implicit __context__, as mlflow/utils/rest_utils.py raises
    except type(outer) as exc:
        return exc


def _http_error(status: int) -> requests.exceptions.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.exceptions.HTTPError(response=response)


@pytest.mark.parametrize(
    ("exc", "transient"),
    [
        (_mlflow_unreachable(), True),
        (
            _raised_while_handling(
                MlflowException("API request failed"),
                requests.exceptions.RetryError("too many 503 error responses"),
            ),
            True,
        ),
        (RestException({"error_code": "TEMPORARILY_UNAVAILABLE", "message": "busy"}), True),
        (RestException({"error_code": "INTERNAL_ERROR", "message": "server error"}), True),
        (_http_error(503), True),
        (sa.exc.TimeoutError("pool exhausted"), True),
        (RestException({"error_code": "INVALID_PARAMETER_VALUE", "message": "bad"}), False),
        (RestException({"error_code": "PERMISSION_DENIED", "message": "no"}), False),
        (_http_error(404), False),
        (MlflowException("Could not find an MLmodel configuration file"), False),
        (OverflowError("int too large to convert to float"), False),
        (RecursionError("maximum recursion depth exceeded"), False),
    ],
    ids=[
        "connection_refused",
        "5xx_retries_spent",
        "rest_503",
        "rest_500",
        "artifact_store_503",
        "pool_timeout",
        "rest_400",
        "rest_403",
        "artifact_store_404",
        "local_mlflow_error",
        "overflow",
        "recursion",
    ],
)
def test_only_unreachable_dependencies_are_transient(exc, transient):
    assert _is_transient(exc) is transient


def test_unreachable_mlflow_is_transient_not_a_failed_run(engine, stream, run_once, model):
    """Scoped re-review of 9a: the wrapped connection error must take the transient path."""
    fill_window(engine, stream[:300], T0, version="2", label=0)
    now = T0 + timedelta(minutes=6)
    result = run_once(engine, now, load_model=failing_model(model, "2", _mlflow_unreachable()))
    assert result.data_passes == []  # nothing marked unavailable, no exception raised
    retry = run_once(engine, now)
    assert retry.data_passes == [T0 + timedelta(minutes=5)]


# --- PR #20 review (Codex) ------------------------------------------------------------------


def never_called(version):
    pytest.fail(f"a window below {MIN_ENTRIES} entries loaded version {version}")


def test_window_below_300_is_insufficient_without_loading_any_model(engine, stream):
    ids = fill_window(engine, stream[: MIN_ENTRIES - 1], T0, label=0)
    loaders = {"load_model": never_called, "load_bundle": never_called}
    loaders["load_holdout"] = never_called
    run_monitoring_once(
        engine,
        now=T0 + timedelta(minutes=6),
        label_delay_sec=LABEL_DELAY,
        submit_training=no_submission,
        **loaders,
    )
    (data,) = _passes(engine).values()
    assert (data["status"], data["n_entries"], data["model_version"]) == (
        "insufficient_data",
        MIN_ENTRIES - 1,
        "1",
    )
    rows = _rows(engine, tables.monitoring_window_rows)
    assert sorted(r["posting_id"] for r in rows) == sorted(ids)
    assert {r["score"] for r in rows} == {0.1}
    metrics = {r["metric"]: r for r in _rows(engine, tables.monitoring_metrics, kind="data")}
    assert (metrics["digit_mad"]["value"], metrics["digit_mad"]["status"]) == (
        None,
        "insufficient_data",
    )
    assert metrics["n_entries"]["status"] == "insufficient_data"
    mature = T0 + timedelta(minutes=5, seconds=LABEL_DELAY + 60)
    run_monitoring_once(
        engine,
        now=mature,
        label_delay_sec=LABEL_DELAY,
        submit_training=no_submission,
        **loaders,
    )
    performance = {
        r["metric"]: r for r in _rows(engine, tables.monitoring_metrics, kind="performance")
    }
    assert performance["labelled_entries"]["value"] == MIN_ENTRIES - 1
    assert performance["label_coverage"]["value"] == 1.0


def large_entry(template: pd.DataFrame, posting_id: str) -> pd.DataFrame:
    """Codex's entry: two debit and two credit lines of 6,000,000 (a 12,000,000 debit total)."""
    first = template.iloc[[0]]
    lines = pd.concat([first] * 4, ignore_index=True)
    return lines.assign(
        posting_id=posting_id,
        amount=6_000_000.0,
        cd_flag=["D", "D", "C", "C"],
        gl_account=[3400, 4930, 1600, 1600],
    )


def test_an_entry_above_ten_million_keeps_every_detector(engine, stream, run_once, bundle):
    fill_window(engine, [*stream[: MIN_ENTRIES - 1], large_entry(stream[0], "big-1")], T0, label=0)
    data = window_data(engine, T0, T0 + timedelta(minutes=6))
    m = compute_data_metrics(data, bundle, bundle.mad_threshold)
    assert m.drift_status == "ok" and m.digit.status in ("pass", "fail") and m.digit.n == 300
    run_once(engine, T0 + timedelta(minutes=6))
    (prepared,) = _passes(engine).values()
    assert prepared["status"] == "ok"
    (digit,) = _rows(engine, tables.monitoring_metrics, metric="digit_mad")
    assert digit["status"] in ("pass", "fail") and digit["value"] is not None


def test_digit_statistic_failure_keeps_the_window(engine, stream, run_once, monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("digit statistic cannot be computed")

    monkeypatch.setattr("jerisk.monitoring.metrics.digit_profile_test_cents", broken)
    fill_window(engine, stream[:MIN_ENTRIES], T0, label=0)
    run_once(engine, T0 + timedelta(minutes=6))
    (prepared,) = _passes(engine).values()
    assert prepared["status"] == "ok"
    assert len(_rows(engine, tables.monitoring_window_rows)) == MIN_ENTRIES
    metrics = {r["metric"]: r for r in _rows(engine, tables.monitoring_metrics, kind="data")}
    assert (metrics["digit_mad"]["value"], metrics["digit_mad"]["status"]) == (None, "unavailable")
    assert metrics["digit_mad"]["details"]["reason"] == "amounts_invalid"
    assert metrics["n_entries"]["status"] == "ok"


_PROFILE = [0.301, 0.176, 0.125, 0.097, 0.079, 0.067, 0.058, 0.051, 0.046]


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("digit_profile.json", json.dumps({"profile": [0.1] * 9})),  # a missing key
        ("digit_profile.json", "[]"),  # a JSON root that is not an object
        # PR #24: values that are not a distribution (nine zeros)
        ("digit_profile.json", json.dumps({"digits": list(range(1, 10)), "profile": [0.0] * 9})),
        ("mad_threshold.json", '{"mad_threshold": 1' + "0" * 400 + "}"),  # F1
        (
            "digit_profile.json",
            json.dumps({"digits": list(range(1, 10)), "profile": [10**400, *_PROFILE[1:]]}),
        ),  # F1
        ("digit_profile.json", "[" * 100_000 + "]" * 100_000),  # F1: nested too deep
        ("mad_threshold.json", '{"mad_threshold": true}'),  # F2: read as 1.0 before
    ],
    ids=[
        "missing_digits",
        "list_root",
        "zero_profile",
        "threshold_beyond_float",
        "share_beyond_float",
        "nested_too_deep",
        "threshold_boolean",
    ],
)
def test_malformed_bundle_is_unavailable_and_later_versions_continue(
    registry, engine, stream, model, parts, bundle, tmp_path, name, text
):
    from jerisk.registry import BUNDLE_DIR, _write_bundle

    good, _run_id = registry
    client = mlflow.MlflowClient()
    bundle_dir = tmp_path / "bad_bundle"
    bundle_dir.mkdir()
    _write_bundle(bundle, bundle_dir)
    (bundle_dir / name).write_text(text + "\n")
    with mlflow.start_run() as run:
        mlflow.set_tag("code_digest", code_digest(PACKAGE_DIR))
        mlflow.log_artifacts(str(bundle_dir), artifact_path=BUNDLE_DIR)
    source = client.get_model_version("je-risk", good).source
    bad = client.create_model_version("je-risk", source, run_id=run.info.run_id).version
    with pytest.raises(Unavailable) as invalid:
        load_version_bundle(bad)
    assert invalid.value.code == "bundle_invalid"

    fill_window(engine, stream[:MIN_ENTRIES], T0, version=str(bad))
    fill_window(
        engine, stream[MIN_ENTRIES : 2 * MIN_ENTRIES], T0 + timedelta(minutes=5), version=good
    )
    result = run_monitoring_once(
        engine,
        now=T0 + timedelta(minutes=10, seconds=30),
        load_holdout=lambda version: parts[1],
        label_delay_sec=LABEL_DELAY,
        submit_training=no_submission,
    )
    assert result.data_passes == [T0 + timedelta(minutes=5), T0 + timedelta(minutes=10)]
    data = _passes(engine)
    assert data[T0 + timedelta(minutes=5)]["details"] == {"reason": "bundle_invalid"}
    assert data[T0 + timedelta(minutes=10)]["status"] == "ok"


def test_corrupted_model_artifact_is_unavailable_and_later_versions_continue(
    registry, engine, stream, parts, bundle, tmp_path
):
    """F3: a registered version whose ``MLmodel`` is malformed YAML is ``model_invalid``; the
    healthy version's later window is still prepared in the same run."""
    good, _run_id = registry
    client = mlflow.MlflowClient()
    model_dir = tmp_path / "bad_model"
    model_dir.mkdir()
    (model_dir / "MLmodel").write_text("flavors: [unclosed\n")
    with mlflow.start_run() as run:
        mlflow.set_tag("code_digest", code_digest(PACKAGE_DIR))
        mlflow.log_artifacts(str(model_dir), artifact_path="model")
    source = f"{run.info.artifact_uri}/model"
    bad = client.create_model_version("je-risk", source, run_id=run.info.run_id).version
    with pytest.raises(Unavailable) as invalid:
        load_scoring_model(bad)
    assert invalid.value.code == "model_invalid"

    fill_window(engine, stream[:MIN_ENTRIES], T0, version=str(bad))
    fill_window(
        engine, stream[MIN_ENTRIES : 2 * MIN_ENTRIES], T0 + timedelta(minutes=5), version=good
    )
    result = run_monitoring_once(
        engine,
        now=T0 + timedelta(minutes=10, seconds=30),
        load_bundle=lambda version: bundle,
        load_holdout=lambda version: parts[1],
        label_delay_sec=LABEL_DELAY,
        submit_training=no_submission,
    )
    assert result.data_passes == [T0 + timedelta(minutes=5), T0 + timedelta(minutes=10)]
    data = _passes(engine)
    assert data[T0 + timedelta(minutes=5)]["details"] == {"reason": "model_invalid"}
    assert data[T0 + timedelta(minutes=10)]["status"] == "ok"


# --- PR #20 round 6 (Codex re-review 4) -----------------------------------------------------

_ARTIFACT_URI = "http://artifacts.test/store/run-1"  # not an MLflow service URL: plain proxy GET
_BUNDLE_FILES = (
    "reference_features.parquet",
    "digit_profile.json",
    "mad_threshold.json",
    "production_k_fraction.json",
)


class _FakeClient:
    """The registry calls the loaders make, answered without a server. ``refusal`` is raised by
    ``get_model_version``, ``run_refusal`` by ``get_run``."""

    def __init__(
        self,
        refusal: Exception | None = None,
        run_refusal: Exception | None = None,
        artifact_uri: str = _ARTIFACT_URI,
    ):
        self.refusal = refusal
        self.run_refusal = run_refusal
        self.artifact_uri = artifact_uri

    @staticmethod
    def _refuse(refusal, endpoint):
        """Raise ``refusal``; a ``requests.Response`` goes through MLflow's own
        ``verify_rest_response``, as a real answer from the tracking server would."""
        from mlflow.utils import rest_utils

        if isinstance(refusal, requests.Response):
            rest_utils.verify_rest_response(refusal, endpoint)
        raise refusal

    def get_model_version(self, name, version):
        if self.refusal is not None:
            self._refuse(self.refusal, "/api/2.0/mlflow/model-versions/get")
        return SimpleNamespace(name=name, version=version, run_id="run-1")

    def get_run(self, run_id):
        if self.run_refusal is not None:
            self._refuse(self.run_refusal, "/api/2.0/mlflow/runs/get")
        return SimpleNamespace(
            info=SimpleNamespace(run_id=run_id, artifact_uri=self.artifact_uri),
            data=SimpleNamespace(tags={"code_digest": code_digest(PACKAGE_DIR)}),
        )


def _response(status: int, body: bytes = b"") -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = body
    response._content_consumed = True
    response.encoding = "utf-8"
    response.url = _ARTIFACT_URI
    return response


def _json_answer(status: int, error_code: str) -> requests.Response:
    """A JSON error answer of the tracking server."""
    return _response(status, json.dumps({"error_code": error_code, "message": "x"}).encode())


def _http_artifact_store(monkeypatch, files: list[str], answer) -> list[str]:
    """Route the loaders to an ``HttpArtifactRepository`` that lists ``files`` and answers each
    file GET with ``answer()`` (a response, or an exception raised by the transport). The real
    ``download_artifacts`` executor and ``HttpArtifactRepository._download_file`` run; only the
    HTTP transport (``_get_http_response_with_retries``) and the listing are replaced."""
    from mlflow.entities import FileInfo
    from mlflow.store.artifact.http_artifact_repo import HttpArtifactRepository

    def list_artifacts(self, path=None):
        prefix = f"{path}/" if path else ""
        return [
            FileInfo(name, False, 1)
            for name in files
            if name.startswith(prefix) and "/" not in name[len(prefix) :]
        ]

    requested: list[str] = []

    def transport(method, url, *args, **kwargs):
        requested.append(url)
        result = answer()
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(mlflow, "MlflowClient", lambda *args, **kwargs: _FakeClient())
    monkeypatch.setattr(HttpArtifactRepository, "list_artifacts", list_artifacts)
    monkeypatch.setattr("mlflow.utils.rest_utils._get_http_response_with_retries", transport)
    monkeypatch.setattr(
        flow_module,
        "get_artifact_repository",
        lambda uri: HttpArtifactRepository(f"{_ARTIFACT_URI}/model"),
    )
    return requested


_LOADERS = {
    "bundle": (load_version_bundle, [f"reference_bundle/{n}" for n in _BUNDLE_FILES]),
    "model": (load_scoring_model, ["MLmodel"]),
}


@pytest.mark.parametrize("loader", ["bundle", "model"])
def test_artifact_transfer_that_cannot_connect_is_transient(monkeypatch, loader):
    """Fix 1: MLflow's download executor flattens transfer errors into one unchained
    ``MlflowException``; the transfer's own error (a refused connection) is kept and decides."""
    from jerisk.registry import ArtifactTransferError

    load, files = _LOADERS[loader]
    requested = _http_artifact_store(
        monkeypatch, files, lambda: requests.exceptions.ConnectionError("connection refused")
    )
    with pytest.raises(ArtifactTransferError) as raised:
        load("1")
    assert requested and _is_transient(raised.value)
    aggregate = raised.value.__cause__
    assert isinstance(aggregate, MlflowException) and aggregate.error_code == "INTERNAL_ERROR"
    assert aggregate.__cause__ is None and aggregate.__context__ is None
    assert not _is_transient(aggregate)  # what the run would have seen without the transfer


@pytest.mark.parametrize(
    ("loader", "status", "body", "code"),
    [
        ("bundle", 403, b"denied", "bundle_invalid"),
        ("bundle", 404, b"", "bundle_missing"),
        ("bundle", 200, b"not an artifact", "bundle_invalid"),
        ("model", 403, b"denied", "model_invalid"),
        ("model", 404, b"", "model_invalid"),
        ("model", 200, b"flavors: [unclosed\n", "model_invalid"),
    ],
    ids=[
        "bundle_403",
        "bundle_404",
        "bundle_corrupt",
        "model_403",
        "model_404",
        "model_corrupt",
    ],
)
def test_artifact_refused_or_corrupt_is_permanent(monkeypatch, loader, status, body, code):
    """Fix 1: a refusal (403), a missing file (404) or a corrupt file stays permanent, with its
    literal code, through the same executor path."""
    load, files = _LOADERS[loader]
    _http_artifact_store(monkeypatch, files, lambda: _response(status, body))
    with pytest.raises(Unavailable) as raised:
        load("1")
    assert raised.value.code == code
    assert not _is_transient(raised.value)


def test_plain_mlflow_exception_with_a_retry_code_is_transient(monkeypatch, tmp_path):
    """Fix 1: when every transfer fails with one temporary MLflow code, the executor's plain
    ``MlflowException`` carries that code and nothing else; the code alone is enough."""
    from mlflow.store.artifact.http_artifact_repo import HttpArtifactRepository

    def unavailable(self, remote_file_path, local_path):
        raise RestException({"error_code": "TEMPORARILY_UNAVAILABLE", "message": "busy"})

    _http_artifact_store(monkeypatch, ["MLmodel"], lambda: _response(200))
    monkeypatch.setattr(HttpArtifactRepository, "_download_file", unavailable)
    repo = HttpArtifactRepository(_ARTIFACT_URI)
    with pytest.raises(MlflowException) as raised:
        repo.download_artifacts("", str(tmp_path))
    assert type(raised.value) is MlflowException
    assert raised.value.error_code == "TEMPORARILY_UNAVAILABLE"
    assert raised.value.__cause__ is None and raised.value.__context__ is None
    assert _is_transient(raised.value)


@pytest.mark.parametrize(
    ("code", "transient"),
    [
        ("TEMPORARILY_UNAVAILABLE", True),
        ("DEADLINE_EXCEEDED", True),
        ("REQUEST_LIMIT_EXCEEDED", True),
        ("RESOURCE_EXHAUSTED", True),
        ("INTERNAL_ERROR", False),
        ("NOT_IMPLEMENTED", False),  # round 7b: a server error only at a registry call site
        ("RESOURCE_DOES_NOT_EXIST", False),
        ("PERMISSION_DENIED", False),
    ],
)
def test_plain_mlflow_exception_is_transient_only_for_a_retry_code(code, transient):
    from mlflow.protos.databricks_pb2 import ErrorCode

    exc = MlflowException("transfer failed", error_code=ErrorCode.Value(code))
    assert _is_transient(exc) is transient


def test_retry_error_codes_follow_mlflows_own_retry_statuses():
    """The codes treated as temporary are exactly those MLflow maps to a status it retries,
    except status 500 (``INTERNAL_ERROR`` is the default code of every MlflowException)."""
    from mlflow.exceptions import ERROR_CODE_TO_HTTP_STATUS
    from mlflow.utils.request_utils import _TRANSIENT_FAILURE_RESPONSE_CODES

    expected = {
        code
        for code, status in ERROR_CODE_TO_HTTP_STATUS.items()
        if status in _TRANSIENT_FAILURE_RESPONSE_CODES and status != 500
    }
    assert expected == flow_module.MLFLOW_RETRY_ERROR_CODES


def _database_error(sqlstate: str, error=sa.exc.OperationalError, **kwargs) -> Exception:
    import psycopg

    return error("SELECT 1", {}, psycopg.errors.lookup(sqlstate)("server error"), **kwargs)


@pytest.mark.parametrize(
    ("exc", "transient"),
    [
        (_database_error("08006"), True),
        (_database_error("08001"), True),
        (_database_error("53300"), True),
        (_database_error("57P01"), True),
        (_database_error("57P02"), True),
        (_database_error("57P03"), True),
        (_database_error("40001", sa.exc.DBAPIError), True),
        (_database_error("40P01", sa.exc.DBAPIError), True),
        (_database_error("55000", connection_invalidated=True), True),
        (sa.exc.OperationalError("SELECT 1", {}, ConnectionError("refused")), True),
        (_raised_while_handling(RuntimeError("wrapper"), _database_error("57P01")), True),
        (_database_error("55000"), False),
        (_database_error("58P01"), False),
        (_database_error("42P01", sa.exc.ProgrammingError), False),
        (_database_error("23505", sa.exc.IntegrityError), False),
        (_raised_while_handling(RuntimeError("wrapper"), _database_error("55000")), False),
    ],
    ids=[
        "08006_connection_failure",
        "08001_cannot_connect",
        "53300_too_many_connections",
        "57P01_admin_shutdown",
        "57P02_crash_shutdown",
        "57P03_cannot_connect_now",
        "40001_serialization_failure",
        "40P01_deadlock",
        "connection_invalidated",
        "no_sqlstate",
        "chained_transient",
        "55000_object_not_in_prerequisite_state",
        "58P01_undefined_file",
        "42P01_undefined_table",
        "23505_unique_violation",
        "chained_permanent",
    ],
)
def test_database_errors_are_transient_only_by_sqlstate_or_disconnect(exc, transient):
    """Fix 3: an ``OperationalError`` is not transient by its type; the SQLSTATE decides."""
    assert _is_transient(exc) is transient


def test_failure_after_the_version_is_known_keeps_that_version(
    engine, stream, run_once, monkeypatch
):
    """Fix 4: ``UNKNOWN_MODEL_VERSION`` is only for a failure while reading the window or
    choosing its version. Version 17 is chosen, then checking its reference fails: the pass is
    stored under 17 as ``processing_failed`` and the run ends Failed."""
    fill_window(engine, stream[:300], T0, version="17", label=0)

    def broken(conn, version):
        raise KeyError("bug")

    monkeypatch.setattr(flow_module, "_reference_exists", broken)
    with pytest.raises(KeyError):
        run_once(engine, T0 + timedelta(minutes=6))
    (data,) = _passes(engine).values()
    assert (data["model_version"], data["status"], data["details"]) == (
        "17",
        "unavailable",
        {"reason": "processing_failed"},
    )
    metrics = _rows(engine, tables.monitoring_metrics, kind="data")
    assert {m["details"]["model_version"] for m in metrics} == {"17"}
    assert _rows(engine, tables.monitoring_passes, model_version=UNKNOWN_MODEL_VERSION) == []


def test_reference_stores_the_indicator_columns_declared_by_the_feature_code(
    engine, stream, run_once, model
):
    """Fix 5: the flow writes the indicator list explicitly, from ``indicator_columns``; it
    matches the committed fixture the Evidently tests read."""
    from jerisk.features.build import indicator_columns

    fill_window(engine, stream[:MIN_ENTRIES], T0)
    run_once(engine, T0 + timedelta(minutes=6))
    (reference,) = _rows(engine, tables.monitoring_references)
    declared = set(indicator_columns(model.reference, set(model.tiers)))
    categorical = reference["categorical_columns"]
    assert reference["indicator_columns"] == [c for c in categorical if c in declared]
    assert "first_digit" in categorical and "first_digit" not in reference["indicator_columns"]
    committed = json.loads((FIXTURE_DIR / "columns.json").read_text())
    assert reference["indicator_columns"] == committed["indicator"]


@pytest.mark.parametrize(
    ("refusal", "code"),
    [
        (_json_answer(403, "PERMISSION_DENIED"), "registry_denied"),
        (_json_answer(401, "UNAUTHENTICATED"), "registry_denied"),
        (_json_answer(404, "RESOURCE_DOES_NOT_EXIST"), "model_missing"),
        (_response(404, b"Not Found"), "model_missing"),
    ],
    ids=["403", "401", "404", "plain_404"],
)
def test_registry_refusal_is_a_literal_code_and_does_not_fail_the_run(
    engine, stream, run_once, monkeypatch, refusal, code
):
    """Fix 6: a refused ``get_model_version`` is reported at the registry boundary with its own
    code, not ``processing_failed``, and the run completes."""
    monkeypatch.setattr(mlflow, "MlflowClient", lambda *args, **kwargs: _FakeClient(refusal))
    with pytest.raises(Unavailable) as raised:
        load_scoring_model("1")
    assert raised.value.code == code
    fill_window(engine, stream[:MIN_ENTRIES], T0, version="1")
    result = run_once(  # no exception: the run ends Completed
        engine,
        T0 + timedelta(minutes=6),
        load_model=load_scoring_model,
        load_bundle=load_version_bundle,
    )
    assert result.data_passes == [T0 + timedelta(minutes=5)]
    (data,) = _passes(engine).values()
    assert (data["model_version"], data["status"], data["details"]) == (
        "1",
        "unavailable",
        {"reason": code},
    )


# --- PR #20 round 7 (Codex re-review 5) -----------------------------------------------------


def _untrusted_certificate_error(url: str) -> requests.exceptions.SSLError:
    """What requests raises, unchanged, for a server whose certificate it does not trust."""
    with pytest.raises(requests.exceptions.SSLError) as raised:
        requests.get(url, timeout=10)
    return raised.value


def _wrong_version_error(http_url: str) -> requests.exceptions.SSLError:
    """What requests raises, unchanged, for an ``https://`` URL that points at a plain HTTP
    port: ``[SSL: WRONG_VERSION_NUMBER]``, a TLS failure that is neither a certificate refusal
    nor a disconnect."""
    with pytest.raises(requests.exceptions.SSLError) as raised:
        requests.get(http_url.replace("http://", "https://", 1), timeout=10)
    return raised.value


@pytest.fixture
def plain_http_url():
    """A plain HTTP server that answers ``200 ok`` to everything."""
    with _http_server(lambda handler: _answer(handler, 200, b"ok", "text/plain")) as url:
        yield url


def _ssl_disconnect_error(leaf: BaseException) -> requests.exceptions.SSLError:
    """requests' SSLError for a TLS connection closed mid-handshake, chained as requests and
    urllib3 chain it (see ``_untrusted_certificate_error``), over ``leaf``."""
    import urllib3

    inner = _raised_while_handling(urllib3.exceptions.SSLError("connection lost"), leaf)
    retries = urllib3.exceptions.MaxRetryError(None, "/", reason=inner)
    retries.__cause__ = inner
    return _raised_while_handling(requests.exceptions.SSLError(retries), retries)


def test_untrusted_certificate_is_permanent_however_it_is_wrapped(untrusted_https_url):
    """Round 7, finding 2: requests reports a refused certificate as a ConnectionError; it is
    permanent directly, wrapped by MLflow's REST client, and inside a transfer error."""
    from jerisk.monitoring.flow import _tls_failure
    from jerisk.registry import ArtifactTransferError

    direct = _untrusted_certificate_error(untrusted_https_url)
    assert isinstance(direct, requests.exceptions.ConnectionError)
    wrapped = _raised_while_handling(MlflowException("API request failed"), direct)
    transfer = ArtifactTransferError([direct, requests.exceptions.ConnectionError("refused")])
    for exc in (direct, wrapped, transfer):
        assert _tls_failure(exc) == "tls_untrusted"
        assert not _is_transient(exc)


def test_tls_failure_that_is_neither_a_refusal_nor_a_disconnect_is_tls_failed(plain_http_url):
    """Round 7b, I3: an ``https://`` URL on a plain HTTP port fails the same way every time;
    it is permanent, as ``tls_failed``."""
    from jerisk.monitoring.flow import _tls_failure

    direct = _wrong_version_error(plain_http_url)
    assert isinstance(direct, requests.exceptions.ConnectionError)
    assert _tls_failure(direct) == "tls_failed"
    assert not _is_transient(direct)


@pytest.mark.parametrize(
    "leaf",
    [
        __import__("ssl").SSLEOFError(8, "EOF occurred in violation of protocol"),
        __import__("ssl").SSLZeroReturnError(6, "TLS/SSL connection has been closed"),
        ConnectionResetError(54, "Connection reset by peer"),
        BrokenPipeError(32, "Broken pipe"),
    ],
    ids=["ssl_eof", "ssl_zero_return", "reset", "broken_pipe"],
)
def test_tls_disconnect_stays_transient(leaf):
    """Round 7b, I3: only a typed disconnect under a TLS error is transient."""
    from jerisk.monitoring.flow import _tls_failure

    exc = _ssl_disconnect_error(leaf)
    assert _tls_failure(exc) is None
    assert _is_transient(exc)


def test_tls_error_without_a_typed_disconnect_is_tls_failed():
    """Round 7b, I3: requests' SSLError over a urllib3 SSLError that carries no typed cause."""
    import urllib3

    from jerisk.monitoring.flow import _tls_failure

    exc = requests.exceptions.SSLError(urllib3.exceptions.SSLError("no ssl module"))
    assert _tls_failure(exc) == "tls_failed"
    assert not _is_transient(exc)


_TLS_ERRORS = {
    "untrusted": (lambda urls: _untrusted_certificate_error(urls[0]), "tls_untrusted"),
    "wrong_version": (lambda urls: _wrong_version_error(urls[1]), "tls_failed"),
}


@pytest.mark.parametrize("loader", ["bundle", "model"])
@pytest.mark.parametrize("tls", ["untrusted", "wrong_version"])
def test_tls_failure_of_the_artifact_store_has_its_literal_code(
    monkeypatch, untrusted_https_url, plain_http_url, loader, tls
):
    """Round 7, finding 2 and round 7b, I3: the same TLS failure raised by every file transfer
    of both loaders."""
    make_error, code = _TLS_ERRORS[tls]
    error = make_error((untrusted_https_url, plain_http_url))
    load, files = _LOADERS[loader]
    requested = _http_artifact_store(monkeypatch, files, lambda: error)
    with pytest.raises(Unavailable) as raised:
        load("1")
    assert requested and raised.value.code == code


@pytest.mark.parametrize("tls", ["untrusted", "wrong_version"])
def test_tls_failure_of_the_registry_has_its_literal_code_and_the_run_completes(
    engine, stream, run_once, monkeypatch, untrusted_https_url, plain_http_url, tls
):
    """Round 7, finding 2 and round 7b, M3/I3: a real ``MlflowClient`` against the registry, no
    retry. Both loaders write the literal code and the run completes."""
    url, code = {
        "untrusted": (untrusted_https_url, "tls_untrusted"),
        "wrong_version": (plain_http_url.replace("http://", "https://", 1), "tls_failed"),
    }[tls]
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", url)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", url)
    for load in (load_scoring_model, load_version_bundle):
        with pytest.raises(Unavailable) as raised:
            load("1")
        assert raised.value.code == code
    fill_window(engine, stream[:MIN_ENTRIES], T0, version="1")
    result = run_once(  # no exception: the run ends Completed
        engine,
        T0 + timedelta(minutes=6),
        load_model=load_scoring_model,
        load_bundle=load_version_bundle,
    )
    assert result.data_passes == [T0 + timedelta(minutes=5)]
    (data,) = _passes(engine).values()
    assert (data["status"], data["details"]) == ("unavailable", {"reason": code})


def test_untrusted_certificate_of_the_ledger_host_makes_calibration_tls_untrusted(
    tmp_path, monkeypatch, untrusted_https_url
):
    """Round 7, finding 2: the calibration holdout download refused by certificate."""
    from jerisk.data import download

    monkeypatch.setattr(download, "DIB_URL", untrusted_https_url)
    monkeypatch.setattr(flow_module, "DEFAULT_CACHE_DIR", tmp_path / "cache")
    with pytest.raises(Unavailable) as raised:
        load_calibration_holdout("1")
    assert raised.value.code == "tls_untrusted"


def test_transient_error_raised_while_writing_a_tls_pass_stays_transient(untrusted_https_url):
    """Round 7b, I2: an error raised while handling ``Unavailable("tls_untrusted")`` has that
    refusal as its implicit ``__context__``; it is unrelated and must not make the new error
    permanent."""
    refusal = _raised_while_handling(
        Unavailable("tls_untrusted"), _untrusted_certificate_error(untrusted_https_url)
    )
    refusal.__cause__ = refusal.__context__  # ``raise Unavailable(...) from exc``
    database = _raised_while_handling(
        sa.exc.OperationalError("INSERT", {}, Exception("server closed the connection")),
        refusal,
    )
    connection = _raised_while_handling(
        requests.exceptions.ConnectionError("refused"), Unavailable("tls_untrusted")
    )
    connection.__context__.__cause__ = refusal.__cause__
    for exc in (database, connection):
        assert _is_transient(exc)


def test_database_blip_while_writing_a_tls_untrusted_window_retries_it(
    engine, stream, run_once, monkeypatch, untrusted_https_url
):
    """Round 7b, I2, with the real ``_prepare_data_pass`` shape: the bundle loader refuses by
    certificate, and the first write of the ``unavailable`` pass (inside ``except
    Unavailable``) loses the database. Nothing is written, the run does not fail, and the next
    run writes ``tls_untrusted``."""
    cert_error = _untrusted_certificate_error(untrusted_https_url)

    def refused(version):
        raise Unavailable("tls_untrusted") from cert_error

    real_write = flow_module._unavailable_data_pass
    calls = []

    def write_once_failing(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            raise sa.exc.OperationalError("INSERT", {}, Exception("server closed the connection"))
        return real_write(*args, **kwargs)

    monkeypatch.setattr(flow_module, "_unavailable_data_pass", write_once_failing)
    fill_window(engine, stream[:MIN_ENTRIES], T0, version="1")
    now = T0 + timedelta(minutes=6)
    assert run_once(engine, now, load_bundle=refused).data_passes == []  # no exception
    assert _passes(engine) == {}
    assert run_once(engine, now, load_bundle=refused).data_passes == [T0 + timedelta(minutes=5)]
    (data,) = _passes(engine).values()
    assert (data["status"], data["details"]) == ("unavailable", {"reason": "tls_untrusted"})


_RUN_DENIED = [
    _json_answer(403, "PERMISSION_DENIED"),
    _json_answer(401, "UNAUTHENTICATED"),
]


@pytest.mark.parametrize("refusal", _RUN_DENIED, ids=["403", "401"])
def test_denied_tracking_run_lookup_is_registry_denied(
    engine, stream, run_once, monkeypatch, parts, refusal
):
    """Round 7, finding 3: the version lookup is allowed, the run lookup that follows is not.
    Every loader reports it as ``registry_denied`` and the run completes."""
    monkeypatch.setattr(
        mlflow, "MlflowClient", lambda *args, **kwargs: _FakeClient(run_refusal=refusal)
    )
    for load in (
        load_scoring_model,
        load_version_bundle,
        lambda version: check_holdout_identity(version, parts[1]),
    ):
        with pytest.raises(Unavailable) as raised:
            load("1")
        assert raised.value.code == "registry_denied"
    fill_window(engine, stream[:MIN_ENTRIES], T0, version="1")
    result = run_once(
        engine,
        T0 + timedelta(minutes=6),
        load_model=load_scoring_model,
        load_bundle=load_version_bundle,
    )
    assert result.data_passes == [T0 + timedelta(minutes=5)]
    (data,) = _passes(engine).values()
    assert (data["status"], data["details"]) == ("unavailable", {"reason": "registry_denied"})


@contextmanager
def _http_server(handle):
    """A local HTTP server answering every request with ``handle(request_handler)``."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            handle(self)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=15)


def _answer(
    handler,
    status: int,
    body: bytes,
    content_type: str,
    sent: int | None = None,
    headers: dict | None = None,
):
    """Answer ``status`` with ``body``, announcing its full length; send only ``sent`` bytes of
    it (then close) when given."""
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    for name, value in (headers or {}).items():
        handler.send_header(name, value)
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body if sent is None else body[:sent])
    handler.close_connection = True


@pytest.fixture
def served_artifacts(registry, tmp_path, monkeypatch):
    """The registered version's model and reference bundle served by a local HTTP artifact
    store, through the real ``HttpArtifactRepository`` executor and transport; only the listing
    is stubbed. While ``state["cut"]`` is set, every file body is cut short after half of its
    announced length. While ``state["gzip_label"]`` is set, complete bodies are labelled
    ``Content-Encoding: gzip`` without being compressed."""
    from mlflow.entities import FileInfo
    from mlflow.store.artifact.http_artifact_repo import HttpArtifactRepository

    from jerisk.registry import BUNDLE_DIR

    version, run_id = registry
    model_dir = mlflow.artifacts.download_artifacts(
        f"models:/je-risk/{version}", dst_path=str(tmp_path / "served-model")
    )
    bundle_dir = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path=BUNDLE_DIR, dst_path=str(tmp_path / "served-run")
    )
    files = {
        f"model/{p.relative_to(model_dir).as_posix()}": p.read_bytes()
        for p in Path(model_dir).rglob("*")
        if p.is_file()
    } | {
        f"run/{BUNDLE_DIR}/{p.relative_to(bundle_dir).as_posix()}": p.read_bytes()
        for p in Path(bundle_dir).rglob("*")
        if p.is_file()
    }
    state = {"cut": True, "gzip_label": False, "requests": 0}

    def handle(handler):
        state["requests"] += 1
        body = files.get(handler.path.removeprefix("/store/"))
        if body is None:
            _answer(handler, 404, b"", "text/plain")
        else:
            sent = len(body) // 2 if state["cut"] else None
            # A complete body labelled gzip although it is not: corrupt content.
            headers = {"Content-Encoding": "gzip"} if state["gzip_label"] else None
            _answer(handler, 200, body, "application/octet-stream", sent, headers)

    with _http_server(handle) as base:
        store = f"{base}/store"

        def list_artifacts(self, path=None):
            root = self.artifact_uri.removeprefix(f"{store}/")
            prefix = f"{root}/{path}/" if path else f"{root}/"
            entries = {}
            for key, body in files.items():
                if key.startswith(prefix):
                    head, _, tail = key[len(prefix) :].partition("/")
                    rel = f"{path}/{head}" if path else head
                    entries[rel] = FileInfo(rel, bool(tail), None if tail else len(body))
            return list(entries.values())

        monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
        monkeypatch.setattr(
            mlflow,
            "MlflowClient",
            lambda *args, **kwargs: _FakeClient(artifact_uri=f"{store}/run"),
        )
        monkeypatch.setattr(HttpArtifactRepository, "list_artifacts", list_artifacts)
        monkeypatch.setattr(
            flow_module,
            "get_artifact_repository",
            lambda uri: HttpArtifactRepository(f"{store}/model"),
        )
        yield version, state


@pytest.mark.parametrize("loader", ["bundle", "model"])
def test_artifact_cut_short_is_transient_and_loads_on_the_next_attempt(served_artifacts, loader):
    """Round 7, finding 8: an artifact body cut short arrives as requests' ChunkedEncodingError
    inside the transfer error; it is transient, and the loader succeeds once the store
    answers in full."""
    from jerisk.registry import ArtifactTransferError

    version, state = served_artifacts
    load = {"bundle": load_version_bundle, "model": load_scoring_model}[loader]
    with pytest.raises(ArtifactTransferError) as raised:
        load(version)
    assert state["requests"] > 0
    assert any(isinstance(e, requests.exceptions.ChunkedEncodingError) for e in raised.value.errors)
    assert _is_transient(raised.value)
    state["cut"] = False
    loaded = load(version)
    assert loaded is not None


def test_window_whose_artifacts_were_cut_short_is_retried_and_measured(
    engine, stream, run_once, served_artifacts
):
    """Round 7, finding 8: the window stays pending, then is measured on the next run."""
    version, state = served_artifacts
    fill_window(engine, stream[:MIN_ENTRIES], T0, version=version, label=0)
    now = T0 + timedelta(minutes=6)
    loaders = {"load_model": load_scoring_model, "load_bundle": load_version_bundle}
    assert run_once(engine, now, **loaders).data_passes == []
    assert _passes(engine) == {}
    state["cut"] = False
    assert run_once(engine, now, **loaders).data_passes == [T0 + timedelta(minutes=5)]
    (data,) = _passes(engine).values()
    assert data["status"] != "unavailable"


@pytest.mark.parametrize("loader", ["bundle", "model"])
def test_complete_artifact_labelled_gzip_but_corrupt_is_permanent(served_artifacts, loader):
    """Round 7b, I4: requests raises ContentDecodingError only for a complete body that does
    not decode, which is corrupt content: written once as invalid, never retried."""
    version, state = served_artifacts
    state["cut"], state["gzip_label"] = False, True
    load, code = {
        "bundle": (load_version_bundle, "bundle_invalid"),
        "model": (load_scoring_model, "model_invalid"),
    }[loader]
    with pytest.raises(Unavailable) as raised:
        load(version)
    assert raised.value.code == code
    assert any(
        isinstance(e, requests.exceptions.ContentDecodingError)
        for e in raised.value.__cause__.errors
    )


_VERSION_JSON = json.dumps(
    {"model_version": {"name": "je-risk", "version": "1", "run_id": "run-1", "status": "READY"}}
).encode()
_RUN_JSON = json.dumps(
    {
        "run": {
            "info": {
                "run_id": "run-1",
                "experiment_id": "0",
                "status": "FINISHED",
                "artifact_uri": "http://artifacts.invalid/run-1",
                "lifecycle_stage": "active",
            },
            "data": {"tags": [{"key": "code_digest", "value": "digest"}]},
        }
    }
).encode()
_JSON_501 = json.dumps({"error_code": "NOT_IMPLEMENTED", "message": "later"}).encode()
_REGISTRY_ANSWERS = {
    "plain_500": ((500, b"Internal Server Error", "text/plain"), None),
    "plain_501": ((501, b"Not Implemented", "text/plain"), None),
    "plain_502": ((502, b"Bad Gateway", "text/plain"), None),
    "json_501": ((501, _JSON_501, "application/json"), None),
    "plain_403": ((403, b"Forbidden", "text/plain"), "registry_denied"),
    "plain_404": ((404, b"Not Found", "text/plain"), "model_missing"),
    # Round 7c, R1: a 200 that is not an MLflow answer (an SSO proxy's login page).
    "html_200": ((200, b"<html><body>Sign in</body></html>", "text/html"), "registry_unusable"),
}


@pytest.mark.parametrize("answer", list(_REGISTRY_ANSWERS))
@pytest.mark.parametrize("lookup", ["version", "run"])
def test_registry_5xx_is_transient_and_recovers_while_403_and_404_stay_permanent(
    monkeypatch, answer, lookup
):
    """Round 7 finding 9 and round 7b (Zacharie's decision A): a real ``MlflowClient`` against
    a local registry, no retry. A 5xx answer to the version or run lookup, plain-text or JSON,
    is transient and the next lookup succeeds. 403 is ``registry_denied``; 404 stays permanent
    (``model_missing`` for the version lookup); a 200 whose body is not JSON is
    ``registry_unusable`` (round 7c)."""
    from jerisk.monitoring.flow import _model_version, _tracking_run

    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    first, code = _REGISTRY_ANSWERS[answer]
    success = (200, _VERSION_JSON if lookup == "version" else _RUN_JSON, "application/json")
    answers = [first, success]

    def handle(handler):
        _answer(handler, *answers.pop(0))

    with _http_server(handle) as url:
        client = mlflow.MlflowClient(tracking_uri=url, registry_uri=url)

        def read():
            if lookup == "version":
                return _model_version(client, "1").run_id
            return _tracking_run(client, "run-1").info.run_id

        if code is None:
            with pytest.raises(Exception) as raised:
                read()
            assert _is_transient(raised.value)
            assert read() == "run-1"
        elif lookup == "run" and code == "model_missing":
            with pytest.raises(MlflowException) as missing:
                read()
            assert not _is_transient(missing.value)  # written processing_failed
        else:
            with pytest.raises(Unavailable) as refused:
                read()
            assert refused.value.code == code


@pytest.mark.parametrize("loader", ["bundle", "model"])
def test_registry_502_inside_a_loader_is_transient(monkeypatch, loader):
    """Round 7b: every registry read of the loaders goes through a registry call site, also
    the run lookup of the bundle and the version resolution of the ``models:/`` repository."""
    from jerisk.registry import PACKAGE_DIR as package

    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    run = json.loads(_RUN_JSON)
    run["run"]["data"]["tags"][0]["value"] = code_digest(package)
    failing = {"bundle": "/runs/get", "model": "/model-versions/get-download-uri"}[loader]

    def handle(handler):
        path = handler.path.split("?")[0]
        if path.endswith(failing):
            _answer(handler, 502, b"Bad Gateway", "text/plain")
        elif path.endswith("/model-versions/get"):
            _answer(handler, 200, _VERSION_JSON, "application/json")
        elif path.endswith("/registered-models/get"):
            _answer(handler, 200, b'{"registered_model": {"name": "je-risk"}}', "application/json")
        elif path.endswith("/runs/get"):
            _answer(handler, 200, json.dumps(run).encode(), "application/json")
        else:
            _answer(handler, 404, b"Not Found", "text/plain")

    with _http_server(handle) as url:
        monkeypatch.setenv("MLFLOW_TRACKING_URI", url)
        monkeypatch.setenv("MLFLOW_REGISTRY_URI", url)
        load = {"bundle": load_version_bundle, "model": load_scoring_model}[loader]
        with pytest.raises(Exception) as raised:
            load("1")
    assert not isinstance(raised.value, Unavailable)
    assert _is_transient(raised.value)


def test_registry_status_is_read_through_mlflows_verify_rest_response():
    """Round 8 guard: the registry rule reads the real HTTP status through a wrapper of
    ``mlflow.utils.rest_utils.verify_rest_response``, which ``call_endpoint`` looks up at call
    time. Outside a registry read the wrapper changes nothing. Exceptions raised without an
    HTTP answer keep MLflow's default ``error_class`` ``CLIENT_INTERNAL_ERROR``."""
    from mlflow.utils import rest_utils

    assert rest_utils.verify_rest_response is flow_module._verify_rest_response_keeping_status
    with pytest.raises(MlflowException) as raised:
        rest_utils.verify_rest_response(_response(405, b"Method Not Allowed"), "/api/2.0/x")
    assert raised.value.error_code == "INTERNAL_ERROR"  # what MLflow alone makes of a 405
    assert flow_module._REGISTRY_ANSWERS.get() is None
    assert MlflowException("API request failed").error_class == "CLIENT_INTERNAL_ERROR"


@pytest.mark.parametrize("lookup", ["version", "run"])
def test_registry_redirect_loop_is_registry_unusable(monkeypatch, lookup):
    """Round 7c, R1: a redirect loop (requests' TooManyRedirects inside MLflow's
    transport-exception wrapper) is a configuration error, written once."""
    from jerisk.monitoring.flow import _model_version, _tracking_run

    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")

    def handle(handler):
        handler.send_response(302)
        handler.send_header("Location", handler.path)
        handler.send_header("Content-Length", "0")
        handler.end_headers()

    with _http_server(handle) as url:
        client = mlflow.MlflowClient(tracking_uri=url, registry_uri=url)
        read = {
            "version": lambda: _model_version(client, "1"),
            "run": lambda: _tracking_run(client, "run-1"),
        }[lookup]
        with pytest.raises(Unavailable) as raised:
            read()
    assert raised.value.code == "registry_unusable"
    assert isinstance(raised.value.__cause__.__context__, requests.exceptions.TooManyRedirects)


def test_unreachable_registry_stays_transient_through_the_transport_wrapper(monkeypatch):
    """Round 7c, R1: MLflow wraps a refused connection in the same client-side
    ``INTERNAL_ERROR`` (``rest_utils.http_request``), with the requests error as its implicit
    ``__context__``; that typed error keeps it transient, not ``registry_unusable``."""
    import socket

    from jerisk.monitoring.flow import _model_version

    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    port = socket.create_server(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{port.getsockname()[1]}"
    port.close()  # nothing listens: connection refused
    client = mlflow.MlflowClient(tracking_uri=url, registry_uri=url)
    with pytest.raises(MlflowException) as raised:
        _model_version(client, "1")
    assert raised.value.error_class == "CLIENT_INTERNAL_ERROR"
    assert isinstance(raised.value.__context__, requests.exceptions.ConnectionError)
    assert _is_transient(raised.value)


def test_unsupported_artifact_scheme_from_the_registry_is_registry_unusable(monkeypatch):
    """Round 7c, R1: the artifact repository registry refuses a scheme with a client-side
    ``INTERNAL_ERROR``; read through a registry call site, it is permanent."""
    from jerisk.monitoring.flow import _registry_read

    with pytest.raises(Unavailable) as raised:
        _registry_read(lambda: flow_module.get_artifact_repository("nosuchscheme://bucket/x"))
    assert raised.value.code == "registry_unusable"


def _read_timeout() -> requests.exceptions.ReadTimeout:
    """requests' ReadTimeout over the builtin TimeoutError, as urllib3 chains it."""
    return _raised_while_handling(
        requests.exceptions.ReadTimeout("read timed out"), TimeoutError("timed out")
    )


@pytest.mark.parametrize("tls", ["untrusted", "wrong_version"])
def test_one_permanent_tls_transfer_makes_the_download_permanent(
    untrusted_https_url, plain_http_url, tls
):
    """Round 7c, R2: a disconnect only excuses the TLS error it wraps. A timeout in one
    transfer does not make another transfer's TLS failure transient."""
    from jerisk.monitoring.flow import _tls_failure
    from jerisk.registry import ArtifactTransferError

    make_error, code = _TLS_ERRORS[tls]
    failure = make_error((untrusted_https_url, plain_http_url))
    exc = ArtifactTransferError([failure, _read_timeout(), failure])
    assert _tls_failure(exc) == code
    assert not _is_transient(exc)


def test_tls_failure_in_one_bundle_file_is_permanent_despite_a_timeout_in_another(
    monkeypatch, plain_http_url
):
    """Round 7c, R2, through the loader: the bundle files fail alternately with a wrong TLS
    version and a read timeout."""
    errors = [_wrong_version_error(plain_http_url), _read_timeout()]
    calls = iter(range(100))
    _http_artifact_store(
        monkeypatch, _LOADERS["bundle"][1], lambda: errors[next(calls) % len(errors)]
    )
    with pytest.raises(Unavailable) as raised:
        load_version_bundle("1")
    assert raised.value.code == "tls_failed"


# --- PR #20 round 8 (Codex re-review 6): the registry rule reads the real HTTP status ---------


# The registry reads the loaders make, each answered by one scripted endpoint of the module's
# registry; every other endpoint answers as a healthy MLflow server would.
_READ_ENDPOINTS = {
    "version": "/model-versions/get",
    "run": "/runs/get",
    "download_uri": "/model-versions/get-download-uri",
}
_HEALTHY_ANSWERS = {
    "/model-versions/get": _VERSION_JSON,
    "/runs/get": _RUN_JSON,
    "/model-versions/get-download-uri": b'{"artifact_uri": "http://artifacts.invalid/run-1/m"}',
    "/registered-models/get": b'{"registered_model": {"name": "je-risk"}}',
}


@pytest.fixture(scope="module")
def scripted_registry():
    """One local registry for a whole parametrization. ``state["endpoint"]`` answers with
    ``state["next"]`` (status, body, content type); every other endpoint answers healthily.
    The environment is set per test (``registry_client``), not here, so nothing leaks into
    later tests."""
    state = {"endpoint": None, "next": None}

    def handle(handler):
        path = handler.path.split("?")[0]
        if state["endpoint"] is not None and path.endswith(state["endpoint"]):
            _answer(handler, *state["next"])
            return
        for endpoint in sorted(_HEALTHY_ANSWERS, key=len, reverse=True):
            if path.endswith(endpoint):
                _answer(handler, 200, _HEALTHY_ANSWERS[endpoint], "application/json")
                return
        _answer(handler, 404, b"Not Found", "text/plain")

    with _http_server(handle) as url:
        yield url, state


@pytest.fixture
def registry_client(scripted_registry, monkeypatch):
    """A real ``MlflowClient`` on the module's registry, without retries, for one test."""
    url, state = scripted_registry
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", url)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", url)
    state["endpoint"] = state["next"] = None
    return mlflow.MlflowClient(tracking_uri=url, registry_uri=url), state


def _registry_lookup(client, read: str):
    """The registry read ``read`` as the loaders make it."""
    from jerisk.monitoring.flow import _model_repository, _model_version, _tracking_run

    if read == "version":
        return _model_version(client, "1")
    if read == "run":
        return _tracking_run(client, "run-1")
    return _model_repository("1")


def _status_body(status: int, form: str) -> tuple[int, bytes, str]:
    """An answer of ``status`` in ``form``: plain text, or JSON with the error code an MLflow
    server would give that status."""
    from mlflow.exceptions import HTTP_STATUS_TO_ERROR_CODE

    if form == "plain":
        return status, b"Some proxy or server message", "text/plain"
    code = HTTP_STATUS_TO_ERROR_CODE.get(status, "INTERNAL_ERROR")
    return status, json.dumps({"error_code": code, "message": "x"}).encode(), "application/json"


# Round 8b, R8-1: 200 answers MLflow accepts or parses but the client cannot use. MLflow turns
# an empty body and "200 OK" into ``{}`` (``rest_utils.py:451-455``); ``{}`` and unknown keys
# parse into an empty entity; a known field of the wrong type raises protobuf's ``ParseError``;
# an entity of another version or run answers a question that was not asked.
_UNUSABLE_200 = {
    "html": {r: b"<html><body>Sign in</body></html>" for r in _READ_ENDPOINTS},
    "empty": {r: b"" for r in _READ_ENDPOINTS},
    "armeria_ok": {r: b"200 OK" for r in _READ_ENDPOINTS},
    "empty_json": {r: b"{}" for r in _READ_ENDPOINTS},
    "unknown_key": {r: b'{"foo": 1}' for r in _READ_ENDPOINTS},
    "wrong_type": {
        "version": b'{"model_version": {"run_id": 5}}',
        "run": b'{"run": 3}',
        "download_uri": b'{"artifact_uri": 5}',
    },
    "other_entity": {
        "version": json.dumps(
            {"model_version": {"name": "other-model", "version": "1", "run_id": "run-1"}}
        ).encode(),
        "run": _RUN_JSON.replace(b'"run_id": "run-1"', b'"run_id": "run-2"'),
    },
}
_EXHAUSTIVE = [
    (read, status, form)
    for read in _READ_ENDPOINTS
    for status in range(400, 600)
    for form in ("plain", "json")
] + [(read, 200, kind) for kind, bodies in _UNUSABLE_200.items() for read in bodies]


@pytest.mark.parametrize(
    ("read", "status", "form"), _EXHAUSTIVE, ids=[f"{r}-{s}-{f}" for r, s, f in _EXHAUSTIVE]
)
def test_every_registry_status_follows_the_status_table(registry_client, read, status, form):
    """Round 8 and 8b: for each registry read the loaders make (the version lookup, the run
    lookup, the download URI of the ``models:/`` repository), every HTTP status 400-599 in
    plain text and JSON, and every 200 the client cannot use, through a real ``MlflowClient``,
    gives exactly what ``REGISTRY_STATUS_TABLE`` says: transient (and the next read succeeds),
    ``registry_denied``, ``registry_unusable``, or for 404 ``model_missing`` on the reads that
    resolve the version and ``processing_failed`` (the error propagates) on the run lookup."""
    from jerisk.monitoring.flow import registry_status_outcome

    client, state = registry_client
    state["endpoint"] = _READ_ENDPOINTS[read]
    if status == 200:
        state["next"] = (200, _UNUSABLE_200[form][read], "text/html")
    else:
        state["next"] = _status_body(status, form)
    expected = registry_status_outcome(status)
    with pytest.raises(Exception) as raised:
        _registry_lookup(client, read)
    if expected == "transient":
        assert _is_transient(raised.value), (read, status, form, raised.value)
        state["endpoint"] = None
        assert _registry_lookup(client, read) is not None
    elif expected == "not_found" and read == "run":
        assert not isinstance(raised.value, Unavailable), raised.value
        assert not _is_transient(raised.value)  # written processing_failed
    else:
        code = "model_missing" if expected == "not_found" else expected
        assert isinstance(raised.value, Unavailable), (read, status, form, raised.value)
        assert raised.value.code == code
        assert not _is_transient(raised.value)


_RETRIES_AT_IMPORT = os.environ.get("MLFLOW_HTTP_REQUEST_MAX_RETRIES")


def test_mlflow_retry_setting_of_the_registry_tests_does_not_leak():
    """Round 8b, R8-3: the module's shared registry sets no environment of its own; this test
    runs after the exhaustive one in file order and finds the value the session started with."""
    assert os.environ.get("MLFLOW_HTTP_REQUEST_MAX_RETRIES") == _RETRIES_AT_IMPORT


@pytest.mark.parametrize("read", list(_READ_ENDPOINTS))
@pytest.mark.parametrize("loader", ["model", "bundle", "holdout"])
def test_unusable_200_inside_a_loader_is_registry_unusable(monkeypatch, parts, loader, read):
    """Round 8b, R8-1: a 200 ``{}`` to any registry read a loader makes is ``registry_unusable``
    at that read, not a crash further on (``get_run(None)`` raised ``TypeError``) and not
    ``model_invalid`` (an empty download URI would make a local artifact repository of the
    working directory). Only the scoring model resolves a download URI."""
    from jerisk.registry import PACKAGE_DIR as package

    if read == "download_uri" and loader != "model":
        pytest.skip("only load_scoring_model builds a models:/ repository")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    run = json.loads(_RUN_JSON)
    run["run"]["data"]["tags"][0]["value"] = code_digest(package)
    healthy = {**_HEALTHY_ANSWERS, "/runs/get": json.dumps(run).encode()}
    healthy[_READ_ENDPOINTS[read]] = b"{}"

    def handle(handler):
        path = handler.path.split("?")[0]
        for endpoint in sorted(healthy, key=len, reverse=True):
            if path.endswith(endpoint):
                _answer(handler, 200, healthy[endpoint], "application/json")
                return
        _answer(handler, 404, b"Not Found", "text/plain")

    with _http_server(handle) as url:
        monkeypatch.setenv("MLFLOW_TRACKING_URI", url)
        monkeypatch.setenv("MLFLOW_REGISTRY_URI", url)
        load = {
            "model": load_scoring_model,
            "bundle": load_version_bundle,
            "holdout": lambda version: check_holdout_identity(version, parts[1]),
        }[loader]
        with pytest.raises(Unavailable) as raised:
            load("1")
    assert raised.value.code == "registry_unusable"


def test_flows_service_bounds_mlflow_retries_like_the_api_image():
    """Round 8b, R8-5: the flows service, which runs the monitoring flow, sets MLflow's retry
    count and request timeout to the api image's values, so a failing registry read reaches
    its verdict in seconds. The worker (``monitoring/app.py``) does not read the registry."""
    import yaml

    root = Path(__file__).resolve().parents[1]
    words = (root / "docker" / "api.Dockerfile").read_text().split()
    api = dict(w.split("=", 1) for w in words if w.startswith("MLFLOW_HTTP_"))
    assert set(api) == {"MLFLOW_HTTP_REQUEST_MAX_RETRIES", "MLFLOW_HTTP_REQUEST_TIMEOUT"}
    services = yaml.safe_load((root / "docker-compose.yml").read_text())["services"]
    flows = services["flows"]["environment"]
    assert {name: flows.get(name) for name in api} == api
    assert "mlflow" not in (root / "monitoring" / "app.py").read_text().lower()


def test_registry_status_table_matches_the_rule():
    """Round 8: the table's rows, as the README states them."""
    from jerisk.monitoring.flow import registry_status_outcome

    outcomes = {s: registry_status_outcome(s) for s in range(200, 600)}
    assert {s for s, o in outcomes.items() if o == "transient"} == {408, 429} | set(range(500, 600))
    assert {s for s, o in outcomes.items() if o == "registry_denied"} == {401, 403}
    assert {s for s, o in outcomes.items() if o == "not_found"} == {404}
    assert {s for s, o in outcomes.items() if o == "registry_unusable"} == (
        set(range(200, 400)) | (set(range(400, 500)) - {401, 403, 404, 408, 429})
    )


def _registry_backed_bundle(bundle):
    """A bundle loader that makes the real registry version lookup, then returns ``bundle``."""
    from jerisk.monitoring.flow import _model_version

    def load(version):
        _model_version(mlflow.MlflowClient(), version)
        return bundle

    return load


@pytest.mark.parametrize(("status", "body"), [(405, b"No"), (410, b"No"), (200, b"{}")])
def test_unusable_registry_answer_is_written_once_and_never_asked_again(
    engine, stream, run_once, monkeypatch, bundle, status, body
):
    """Round 8, Codex re-review 6 finding 1, and round 8b R8-1 (a 200 ``{}``): two runs over
    the same 300-entry window. The first writes ``registry_unusable``; the second makes no
    registry call at all."""
    calls = []

    def handle(handler):
        calls.append(handler.path)
        _answer(handler, status, body, "text/plain")

    with _http_server(handle) as url:
        monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
        monkeypatch.setenv("MLFLOW_TRACKING_URI", url)
        monkeypatch.setenv("MLFLOW_REGISTRY_URI", url)
        fill_window(engine, stream[:MIN_ENTRIES], T0, version="1")
        now = T0 + timedelta(minutes=6)
        load_bundle = _registry_backed_bundle(bundle)
        first = run_once(engine, now, load_bundle=load_bundle)
        assert first.data_passes == [T0 + timedelta(minutes=5)] and len(calls) == 1
        second = run_once(engine, now, load_bundle=load_bundle)
        assert second.data_passes == [] and len(calls) == 1
    (data,) = _passes(engine).values()
    assert (data["status"], data["details"]) == ("unavailable", {"reason": "registry_unusable"})


def test_registry_json_500_is_retried_then_measured(engine, stream, run_once, monkeypatch, bundle):
    """Round 8, Codex re-review 6 finding 2: a JSON 500 whose ``error_class`` is
    ``CLIENT_INTERNAL_ERROR`` is what an MLflow server sends for its own unexpected failure;
    by its status it is transient. The window stays pending, then is measured."""
    server_error = json.dumps(
        {"error_code": "INTERNAL_ERROR", "message": "db", "error_class": "CLIENT_INTERNAL_ERROR"}
    ).encode()
    answers = [(500, server_error, "application/json"), (200, _VERSION_JSON, "application/json")]

    def handle(handler):
        _answer(handler, *answers.pop(0))

    with _http_server(handle) as url:
        monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
        monkeypatch.setenv("MLFLOW_TRACKING_URI", url)
        monkeypatch.setenv("MLFLOW_REGISTRY_URI", url)
        fill_window(engine, stream[:MIN_ENTRIES], T0, version="1", label=0)
        now = T0 + timedelta(minutes=6)
        load_bundle = _registry_backed_bundle(bundle)
        assert run_once(engine, now, load_bundle=load_bundle).data_passes == []
        assert _passes(engine) == {}
        assert run_once(engine, now, load_bundle=load_bundle).data_passes == [
            T0 + timedelta(minutes=5)
        ]
    (data,) = _passes(engine).values()
    assert data["status"] != "unavailable"


@pytest.mark.parametrize(
    ("error_class", "outcome"),
    [("CLIENT_INTERNAL_ERROR", "registry_unusable"), ("SOMETHING_ELSE", "propagates")],
)
def test_error_without_an_http_answer_follows_the_class_rule(error_class, outcome):
    """Round 8: an ``MlflowException`` raised without any HTTP answer (no status recorded):
    ``CLIENT_INTERNAL_ERROR`` is ``registry_unusable``; any other class propagates and is
    written ``processing_failed``. A wrapped transport failure stays transient."""
    from jerisk.monitoring.flow import _registry_read

    def read():
        raise MlflowException("no answer", error_class=error_class)

    if outcome == "registry_unusable":
        with pytest.raises(Unavailable) as raised:
            _registry_read(read)
        assert raised.value.code == "registry_unusable"
    else:
        with pytest.raises(MlflowException) as raised:
            _registry_read(read)
        assert not _is_transient(raised.value)
    with pytest.raises(MlflowException) as wrapped:
        _registry_read(lambda: (_ for _ in ()).throw(_mlflow_unreachable()))
    assert _is_transient(wrapped.value)


def test_conflicting_404_on_run_lookup_is_written_once(engine, stream, run_once, monkeypatch):
    calls = []

    def handle(handler):
        calls.append(handler.path.split("?")[0])
        if calls[-1].endswith("/runs/get"):
            _answer(
                handler,
                404,
                b'{"error_code":"INTERNAL_ERROR","message":"gone"}',
                "application/json",
            )
        else:
            _answer(handler, 200, _VERSION_JSON, "application/json")

    with _http_server(handle) as url:
        monkeypatch.setenv("MLFLOW_TRACKING_URI", url)
        monkeypatch.setenv("MLFLOW_REGISTRY_URI", url)
        fill_window(engine, stream[:MIN_ENTRIES], T0, version="1")
        now = T0 + timedelta(minutes=6)
        with pytest.raises(MlflowException):
            run_once(engine, now, load_bundle=load_version_bundle)
        (data,) = _passes(engine).values()
        assert (data["status"], data["details"]["reason"]) == ("unavailable", "processing_failed")
        assert run_once(engine, now, load_bundle=load_version_bundle).data_passes == []
        assert sum(path.endswith("/runs/get") for path in calls) == 1


@pytest.mark.parametrize("uri", [None, ""])
def test_missing_run_artifact_uri_refused_before_bundle_access(monkeypatch, uri):
    run = json.loads(_RUN_JSON)
    if uri is None:
        del run["run"]["info"]["artifact_uri"]
    else:
        run["run"]["info"]["artifact_uri"] = uri

    def handle(handler):
        body = json.dumps(run).encode() if "/runs/get" in handler.path else _VERSION_JSON
        _answer(handler, 200, body, "application/json")

    with _http_server(handle) as url:
        monkeypatch.setenv("MLFLOW_TRACKING_URI", url)
        monkeypatch.setenv("MLFLOW_REGISTRY_URI", url)
        monkeypatch.setattr(
            flow_module,
            "load_reference_bundle_at",
            lambda _: pytest.fail("unexpected artifact access"),
        )
        with pytest.raises(Unavailable) as refused:
            load_version_bundle("1")
        assert refused.value.code == "registry_unusable"


# --- first-digit threshold per version (study 2026-12-04) -----------------------------------


def _digit_threshold(engine):
    return _rows(engine, tables.monitoring_thresholds, metric="digit_mad")


def test_digit_threshold_is_calibrated_once_per_version(engine, stream, run_once, parts, bundle):
    fill_window(engine, stream[:300], T0)
    fill_window(engine, stream[300:600], T0 + timedelta(minutes=5))
    run_once(engine, T0 + timedelta(minutes=6))
    run_once(engine, T0 + timedelta(minutes=11))
    (row,) = _digit_threshold(engine)
    expected = calibrate_mad_threshold(
        clean_entry_amounts(calibration_half(parts[1])), bundle.digit_profile
    )
    assert row["value"] == pytest.approx(expected) == pytest.approx(bundle.mad_threshold)
    assert (row["model_version"], row["status"], row["alerts"]) == ("1", "ok", False)
    assert (row["q"], row["n_windows"], row["window_size"], row["seed"]) == (0.99, 200, 300, 0)
    assert row["details"]["reason"] == "false_alarm_rate_above_bound"


def test_digit_status_uses_the_stored_threshold_not_the_bundle(engine, stream, run_once, bundle):
    fill_window(engine, stream[:300], T0)
    run_once(engine, T0 + timedelta(minutes=6))
    with engine.begin() as conn:
        conn.execute(
            tables.monitoring_thresholds.update()
            .where(tables.monitoring_thresholds.c.metric == "digit_mad")
            .values(value=0.0)
        )
    fill_window(engine, stream[300:600], T0 + timedelta(minutes=5))
    run_once(engine, T0 + timedelta(minutes=11))
    second = _rows(
        engine, tables.monitoring_metrics, metric="digit_mad", window_end=T0 + timedelta(minutes=10)
    )
    (digit,) = second
    assert digit["status"] == "fail" and digit["details"]["mad_threshold"] == 0.0
    assert digit["details"]["alerts"] is False
    assert bundle.mad_threshold > 0  # the registry's record is untouched


def test_digit_threshold_unavailable_with_its_calibration(engine, stream, run_once):
    fill_window(engine, stream[:300], T0)

    def other_population(version):
        raise Unavailable("holdout_mismatch")

    run_once(engine, T0 + timedelta(minutes=6), load_holdout=other_population)
    (row,) = _digit_threshold(engine)
    assert (row["value"], row["status"], row["alerts"]) == (None, "unavailable", False)
    assert row["details"]["reason"] == "holdout_mismatch"
    (digit,) = _rows(engine, tables.monitoring_metrics, metric="digit_mad")
    assert (digit["value"], digit["status"]) == (None, "unavailable")
    assert digit["details"]["reason"] == "threshold_unavailable"


def test_digit_calibration_failure_keeps_drift_and_later_versions(engine, stream, run_once, bundle):
    # A profile that bypassed the loader's checks: calibrate_mad_threshold refuses it.
    broken = dataclasses.replace(bundle, digit_profile=np.zeros(9))
    fill_window(engine, stream[:MIN_ENTRIES], T0, version="1", label=0)
    fill_window(
        engine,
        stream[MIN_ENTRIES : 2 * MIN_ENTRIES],
        T0 + timedelta(minutes=5),
        version="2",
        label=0,
    )
    result = run_once(
        engine,
        T0 + timedelta(minutes=10, seconds=30),
        load_bundle=lambda version: broken if version == "1" else bundle,
    )
    first, second = T0 + timedelta(minutes=5), T0 + timedelta(minutes=10)
    assert result.data_passes == [first, second]
    assert first in result.performance_passes  # labels of the first window are mature
    data = _passes(engine)
    assert data[first]["status"] == "ok" and data[second]["status"] == "ok"
    rows = {r["model_version"]: r for r in _digit_threshold(engine)}
    assert (rows["1"]["value"], rows["1"]["status"]) == (None, "unavailable")
    assert rows["1"]["details"]["reason"] == "threshold_unavailable"
    assert rows["2"]["status"] == "ok" and rows["2"]["value"] is not None
    digits = {
        r["window_end"].replace(tzinfo=UTC): r
        for r in _rows(engine, tables.monitoring_metrics, metric="digit_mad")
    }
    assert (digits[first]["value"], digits[first]["status"]) == (None, "unavailable")
    assert digits[first]["details"]["reason"] == "threshold_unavailable"
    assert digits[second]["status"] in ("pass", "fail")


def test_digit_statistic_needs_a_threshold(engine, stream, bundle):
    fill_window(engine, stream[:MIN_ENTRIES], T0)
    m = compute_data_metrics(window_data(engine, T0, T0 + timedelta(minutes=6)), bundle, None)
    assert m.drift_status == "ok"
    assert (m.digit, m.digit_reason) == (None, "threshold_unavailable")


def test_permanent_holdout_error_writes_the_digit_row_once_and_fails_the_run(
    engine, stream, run_once
):
    """PR #24 merged onto #20's rules: the holdout's permanent error makes the digit row
    ``processing_failed`` too; written once with the calibration row, the run ends Failed once."""
    fill_window(engine, stream[:300], T0)

    def broken(version):
        raise KeyError("bug")

    with pytest.raises(KeyError):
        run_once(engine, T0 + timedelta(minutes=6), load_holdout=broken)
    (row,) = _digit_threshold(engine)
    assert (row["value"], row["status"], row["alerts"]) == (None, "unavailable", False)
    assert row["details"]["reason"] == "processing_failed"
    (data,) = _passes(engine).values()
    assert data["status"] == "ok"
    fill_window(engine, stream[300:600], T0 + timedelta(minutes=5))
    result = run_once(engine, T0 + timedelta(minutes=11), load_holdout=broken)  # not reloaded
    assert result.data_passes == [T0 + timedelta(minutes=10)]
    (digit,) = _rows(
        engine, tables.monitoring_metrics, metric="digit_mad", window_end=T0 + timedelta(minutes=10)
    )
    assert digit["details"]["reason"] == "threshold_unavailable"


def test_unexpected_digit_calibration_error_is_processing_failed_once(
    engine, stream, run_once, monkeypatch
):
    """An unexpected error in the digit calibration alone: the digit row is written once as
    ``processing_failed``, the drift calibration and the window stand, the run ends Failed, and
    later windows of the version read the stored row without calibrating again."""
    calls = []

    def broken(bundle, holdout):
        calls.append(1)
        raise RuntimeError("bug")

    monkeypatch.setattr(flow_module, "prepare_digit_threshold", broken)
    fill_window(engine, stream[:300], T0)
    fill_window(engine, stream[300:600], T0 + timedelta(minutes=5))
    with pytest.raises(RuntimeError):
        run_once(engine, T0 + timedelta(minutes=11))
    assert len(calls) == 1
    (row,) = _digit_threshold(engine)
    assert (row["status"], row["details"]["reason"]) == ("unavailable", "processing_failed")
    (calibration,) = _rows(engine, tables.monitoring_calibrations)
    assert calibration["status"] == "ok"
    assert [p["status"] for p in _passes(engine).values()] == ["ok", "ok"]
    assert run_once(engine, T0 + timedelta(minutes=12)).data_passes == []


def test_digit_row_is_calibrated_for_a_version_whose_reference_predates_it(
    engine, stream, run_once
):
    """A volume migrated from #20 (reference and calibration stored, no digit row): the next
    window loads the holdout for the digit row only and leaves the reference as it is."""
    fill_window(engine, stream[:300], T0)
    run_once(engine, T0 + timedelta(minutes=6))
    with engine.begin() as conn:
        conn.execute(
            tables.monitoring_thresholds.delete().where(
                tables.monitoring_thresholds.c.metric == "digit_mad"
            )
        )
    fill_window(engine, stream[300:600], T0 + timedelta(minutes=5))
    run_once(engine, T0 + timedelta(minutes=11))
    (row,) = _digit_threshold(engine)
    assert row["status"] == "ok" and row["value"] is not None
    assert len(_rows(engine, tables.monitoring_calibrations)) == 1
    (digit,) = _rows(
        engine, tables.monitoring_metrics, metric="digit_mad", window_end=T0 + timedelta(minutes=10)
    )
    assert digit["status"] in ("pass", "fail")
