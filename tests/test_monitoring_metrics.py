"""Monitoring, jerisk side (Task 9a): windows, statuses, digit test, top-K, prepared tables.

The Evidently side (drift share, precision and recall) runs in the ``monitoring`` image and is
tested by ``monitoring/tests``. Everything here runs on SQLite with a model fitted on the
fixture; no MLflow server, no Prefect server.
"""

import dataclasses
import json
from datetime import UTC, datetime, timedelta
from itertools import pairwise

import mlflow
import numpy as np
import pandas as pd
import pytest
import requests
import sqlalchemy as sa
from conftest import FIXTURE
from fixtures.make_monitoring_fixture import FIXTURE_DIR, monitoring_fixture_frames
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
    calibration_windows,
    clean_entry_amounts,
    digit_profile_test,
)
from jerisk.monitoring import tables
from jerisk.monitoring.flow import (
    Unavailable,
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


def test_rescored_entry_counts_once_at_its_latest_scoring(engine, stream):
    first = score(engine, stream[0], T0 + timedelta(seconds=10))
    score(engine, stream[1], T0 + timedelta(seconds=20))
    score(engine, stream[0], T0 + timedelta(minutes=6), value=0.9)
    ws = tumbling_windows_at(engine, now=T0 + timedelta(minutes=11))
    assert [(w.start, w.n_entries) for w in ws] == [(T0, 1), (T0 + timedelta(minutes=5), 1)]
    late = window_data(engine, T0 + timedelta(minutes=5), T0 + timedelta(minutes=11))
    assert late.entries.posting_id.tolist() == [first]
    assert late.entries.score.tolist() == [0.9]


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
    m = compute_data_metrics(data, bundle)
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


@pytest.fixture
def run_once(model, bundle, parts):
    """``run_monitoring_once`` with the fixture model, bundle and holdout for every version."""

    def run(engine, now, **loaders):
        defaults = {
            "load_model": lambda version: model,
            "load_bundle": lambda version: bundle,
            "load_holdout": lambda version: parts[1],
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
    fill_window(engine, stream[:30], T0, version="1")
    fill_window(engine, stream[30:50], T0 + timedelta(seconds=1), version="2")
    asked = []

    def load_bundle(version):
        asked.append(version)
        return bundle

    run_once(engine, T0 + timedelta(minutes=6), load_bundle=load_bundle)
    assert asked == ["1"]
    (data_pass,) = _rows(engine, tables.monitoring_passes)
    assert data_pass["model_version"] == "1"
    (n,) = _rows(engine, tables.monitoring_metrics, metric="n_entries")
    assert n["details"]["versions"] == {"1": 30, "2": 20}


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
    fill_window(engine, stream[:30], T0, version="1", label=0)
    fill_window(engine, stream[30:60], T0 + timedelta(minutes=5), version="2", label=0)
    mature = T0 + timedelta(minutes=10, seconds=LABEL_DELAY + 60)
    result = run_once(engine, mature, load_model=failing_model(model, "1", Unavailable(code)))
    first, second = T0 + timedelta(minutes=5), T0 + timedelta(minutes=10)
    assert result.data_passes == [first, second]
    data = _passes(engine)
    assert (data[first]["status"], data[first]["details"]) == ("unavailable", {"reason": code})
    assert data[first]["model_version"] == "1" and data[first]["n_entries"] == 30
    assert data[second]["status"] == "insufficient_data"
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
    assert performance[second]["status"] == "insufficient_data"


def test_reference_of_other_columns_is_unavailable(engine, stream, run_once, bundle):
    fill_window(engine, stream[:20], T0)
    narrow = dataclasses.replace(
        bundle, reference_features=bundle.reference_features.drop(columns=["amount_log"])
    )
    run_once(engine, T0 + timedelta(minutes=6), load_bundle=lambda version: narrow)
    (data,) = _passes(engine).values()
    assert data["status"] == "unavailable" and data["details"] == {"reason": "reference_mismatch"}
    assert _rows(engine, tables.monitoring_references) == []


def test_unscorable_stored_entry_makes_its_window_unavailable(engine, stream, run_once):
    fill_window(engine, stream[:20], T0)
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
    fill_window(engine, stream[30:60], T0 + timedelta(minutes=5), version="2", label=0)
    fill_window(engine, stream[60:90], T0 + timedelta(minutes=10), version="1", label=0)
    down = sa.exc.OperationalError("SELECT 1", {}, ConnectionError("connection refused"))
    now = T0 + timedelta(minutes=10, seconds=30)  # window 2 closed, window 1's labels mature
    result = run_once(engine, now, load_model=failing_model(model, "2", down))
    assert result.data_passes == []  # stopped at the failing window, nothing marked
    assert result.performance_passes == [T0 + timedelta(minutes=5)]
    assert set(_passes(engine)) == {T0 + timedelta(minutes=5)}
    retry = run_once(engine, T0 + timedelta(minutes=16))
    assert retry.data_passes == [T0 + timedelta(minutes=10), T0 + timedelta(minutes=15)]
    assert {r["status"] for r in _passes(engine).values()} == {"insufficient_data"}


def test_unexpected_error_is_raised_after_both_loops(engine, stream, run_once, model):
    fill_window(engine, stream[:30], T0, version="1", label=0)
    run_once(engine, T0 + timedelta(minutes=6))
    fill_window(engine, stream[30:60], T0 + timedelta(minutes=5), version="2")
    now = T0 + timedelta(minutes=10, seconds=30)  # window 2 closed, window 1's labels mature
    with pytest.raises(KeyError):
        run_once(engine, now, load_model=failing_model(model, "2", KeyError("bug")))
    assert set(_passes(engine, "performance")) == {T0 + timedelta(minutes=5)}
    assert set(_passes(engine)) == {T0 + timedelta(minutes=5)}


# --- review fix 2: normal windows to calibrate the drift-share threshold --------------------


def test_calibration_windows_are_prepared_once_per_version(engine, stream, run_once, parts, model):
    fill_window(engine, stream[:20], T0)
    fill_window(engine, stream[20:40], T0 + timedelta(minutes=5))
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
    fill_window(engine, stream[:20], T0)

    def other_population(version):
        raise Unavailable("holdout_mismatch")

    run_once(engine, T0 + timedelta(minutes=6), load_holdout=other_population)
    (calibration,) = _rows(engine, tables.monitoring_calibrations)
    assert calibration["status"] == "unavailable"
    assert calibration["details"] == {"reason": "holdout_mismatch"}
    assert _rows(engine, tables.monitoring_calibration_windows) == []
    (data,) = _passes(engine).values()
    assert data["status"] == "insufficient_data"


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


def test_unreachable_mlflow_is_transient_not_a_failed_run(engine, stream, run_once, model):
    """Scoped re-review of 9a: the wrapped connection error must take the transient path."""
    fill_window(engine, stream[:30], T0, version="2", label=0)
    now = T0 + timedelta(minutes=6)
    result = run_once(engine, now, load_model=failing_model(model, "2", _mlflow_unreachable()))
    assert result.data_passes == []  # nothing marked unavailable, no exception raised
    retry = run_once(engine, now)
    assert retry.data_passes == [T0 + timedelta(minutes=5)]
