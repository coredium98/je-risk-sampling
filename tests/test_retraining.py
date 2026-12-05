"""Task 9b: the retraining rule, its claim and cooldown, and audited-only training data.

The rule mirrors the "Possible manipulation — investigate" population alert. Its drift rows
come from the ``monitoring`` container (Evidently), so these SQLite tests write the monitoring
rows the rule reads directly; ``run_once`` exercises the hook at the end of a monitoring run.
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import mlflow
import pandas as pd
import pytest
import sqlalchemy as sa
from conftest import FIXTURE
from test_monitoring_metrics import (
    LABEL_DELAY,
    T0,
    bundle,
    engine,
    model,
    parts,
    run_once,
    score,
    stream,
)

from jerisk.data.schema import TRAINING_COLUMNS, DataValidationError, validate_ledger
from jerisk.monitoring import tables
from jerisk.monitoring.rules import (
    ALERT_MAX_AGE,
    ALERT_MIN_ENTRIES,
    ALERT_PREVIOUS_WINDOW,
    CLAIM_EXPIRY,
    RetrainingEventInvalid,
    claim_window,
    mark_failed,
    mark_trained,
    released_training_lines,
    should_retrain,
)
from jerisk.training.flow import training_flow

# Fixtures imported from test_monitoring_metrics, used as test arguments below.
FIXTURES = (bundle, engine, model, parts, run_once, stream)

W = T0  # the window judged by most tests (a 5-minute boundary)
NOW = W + timedelta(minutes=2)
N_TRIALS = 2


# --- seeding the rows the rule reads ------------------------------------------------------


def seed_window(
    engine,
    end: datetime,
    *,
    version="1",
    n=600,
    status="ok",
    drift: float | None = 0.5,
    drift_status="ok",
    digit: str | None = None,
    performance=True,
):
    """A data pass at ``end``; its drift row unless ``drift`` is None; optional digit row.

    ``performance`` also writes its performance pass, so a monitoring run leaves it alone.
    """
    with engine.begin() as conn:
        passes = [{"kind": "data", "status": status}]
        if performance:
            passes.append({"kind": "performance", "status": "ok"})
        for p in passes:
            conn.execute(
                tables.monitoring_passes.insert(),
                {
                    "window_end": end,
                    "kind": p["kind"],
                    "window_start": end - timedelta(minutes=5),
                    "model_version": version,
                    "status": p["status"],
                    "n_entries": n,
                    "prepared_at": end,
                    "details": {},
                },
            )
        if drift is not None:
            conn.execute(
                tables.monitoring_metrics.insert(),
                {
                    "window_end": end,
                    "kind": "drift",
                    "metric": "drift_share",
                    "value": drift,
                    "status": drift_status,
                    "details": {"model_version": version},
                },
            )
        if digit is not None:
            conn.execute(
                tables.monitoring_metrics.insert(),
                {
                    "window_end": end,
                    "kind": "data",
                    "metric": "digit_mad",
                    "value": 0.02,
                    "status": digit,
                    "details": {"alerts": False},
                },
            )


def seed_threshold(engine, *, version="1", value: float | None = 0.3, status="ok", alerts=True):
    with engine.begin() as conn:
        conn.execute(
            tables.monitoring_thresholds.insert(),
            {
                "model_version": version,
                "metric": "drift_share",
                "value": value,
                "status": status,
                "alerts": alerts,
                "q": 0.99,
                "n_windows": 200,
                "window_size": 600,
                "seed": 0,
                "details": {},
                "created_at": W - timedelta(days=1),
            },
        )


def drifted(engine, drift=0.5, **kwargs):
    """Two consecutive windows of version 1, the latest drifted above a 0.3 threshold."""
    seed_window(engine, W - timedelta(minutes=5), drift=0.1)
    seed_window(engine, W, drift=drift, **kwargs)
    seed_threshold(engine)


def decide(engine, now=NOW):
    with engine.connect() as conn:
        return should_retrain(conn, now)


def claim(engine, window_end, now, reasons=("drift_above_threshold",)):
    with engine.connect() as conn:
        return claim_window(conn, window_end, now, list(reasons))


def events(engine):
    with engine.connect() as conn:
        return conn.execute(sa.select(tables.retraining_events)).mappings().all()


def event(engine, event_id):
    (row,) = [e for e in events(engine) if e["id"] == event_id]
    return row


# --- the rule mirrors the population alert ----------------------------------------------


def test_alert_constants_match_population_alert():
    # Pinned to grafana/provisioning/alerting/alerts.yml, rule uid "population-drift" (PR #29):
    # n_entries >= 600, window_end within the last 15 minutes, previous window = end - 5 min.
    assert ALERT_MIN_ENTRIES == 600
    assert ALERT_MAX_AGE == timedelta(minutes=15)
    assert ALERT_PREVIOUS_WINDOW == timedelta(minutes=5)


def test_high_drift_triggers(engine):
    drifted(engine)
    decision = decide(engine)
    assert decision.trigger
    assert (decision.window_end, decision.model_version) == (W, "1")
    assert decision.reasons == ["drift_above_threshold"]


def test_tie_does_not_trigger(engine):
    drifted(engine, drift=0.3)
    decision = decide(engine)
    assert not decision.trigger
    assert decision.reasons == ["drift_not_above"]
    assert decision.window_end == W


def test_clean_does_not_trigger(engine):
    assert decide(engine).reasons == ["no_measured_window"]
    drifted(engine, drift=0.1)
    decision = decide(engine)
    assert (decision.trigger, decision.reasons) == (False, ["drift_not_above"])


def test_digit_failure_alone_does_not_trigger(engine):
    drifted(engine, drift=0.1, digit="fail")
    decision = decide(engine)
    assert (decision.trigger, decision.reasons) == (False, ["drift_not_above"])


def test_digit_failure_recorded_when_drift_triggers(engine):
    drifted(engine, digit="fail")
    decision = decide(engine)
    assert decision.trigger
    assert decision.reasons == ["drift_above_threshold", "digit_fail"]


def test_small_window_never_triggers(engine):
    drifted(engine, n=ALERT_MIN_ENTRIES - 1)
    decision = decide(engine)
    assert (decision.trigger, decision.reasons) == (False, ["too_few_entries"])


def test_first_window_of_version_does_not_trigger(engine):
    seed_window(engine, W)
    seed_threshold(engine)
    assert decide(engine).reasons == ["first_window_of_version"]
    # The previous window exists, but under another version: still the first of version 1.
    seed_window(engine, W - timedelta(minutes=5), version="2")
    decision = decide(engine)
    assert (decision.trigger, decision.reasons) == (False, ["first_window_of_version"])


def test_stale_window_does_not_trigger(engine):
    drifted(engine)
    assert decide(engine, now=W + ALERT_MAX_AGE).trigger  # at most 15 minutes old: still fresh
    decision = decide(engine, now=W + timedelta(minutes=16))
    assert (decision.trigger, decision.reasons) == (False, ["window_stale"])


def test_newer_unmeasured_window_is_skipped(engine):
    """A newer data pass still waiting for Evidently does not mask the measured one."""
    drifted(engine)
    seed_window(engine, W + timedelta(minutes=5), drift=None)
    decision = decide(engine, now=W + timedelta(minutes=7))
    assert decision.trigger
    assert decision.window_end == W


def test_unknown_version_and_missing_threshold_do_not_trigger(engine):
    from jerisk.monitoring import flow as flow_module
    from jerisk.monitoring import rules

    assert rules.UNKNOWN_MODEL_VERSION == flow_module.UNKNOWN_MODEL_VERSION
    seed_window(engine, W - timedelta(minutes=5), version="unknown")
    seed_window(engine, W, version="unknown")
    assert decide(engine).reasons == ["version_unknown"]
    # Two later windows of version 1, which has no drift_share threshold row.
    seed_window(engine, W + timedelta(minutes=5))
    seed_window(engine, W + timedelta(minutes=10))
    later = decide(engine, now=W + timedelta(minutes=12))
    assert (later.trigger, later.reasons) == (False, ["threshold_unavailable"])


@pytest.mark.parametrize(
    "threshold",
    [None, {"status": "unavailable", "value": None}, {"alerts": False}],
    ids=["missing", "unavailable", "no_alerts"],
)
def test_threshold_that_cannot_alert_does_not_trigger(engine, threshold):
    seed_window(engine, W - timedelta(minutes=5))
    seed_window(engine, W)
    if threshold is not None:
        seed_threshold(engine, **threshold)
    decision = decide(engine)
    assert (decision.trigger, decision.reasons) == (False, ["threshold_unavailable"])


def test_window_without_ok_drift_is_not_measured(engine):
    seed_window(engine, W - timedelta(minutes=5), status="insufficient_data")
    seed_window(engine, W, drift_status="unavailable")
    seed_threshold(engine)
    assert decide(engine).reasons == ["no_measured_window"]


# --- the claim and the cooldown -----------------------------------------------------------


def test_cooldown_blocks_second_claim(engine):
    first = claim(engine, W, NOW)
    assert first is not None
    assert claim(engine, W + timedelta(minutes=5), NOW + timedelta(minutes=5)) is None
    with engine.begin() as conn:
        assert mark_trained(
            conn,
            first,
            NOW + timedelta(minutes=10),
            run_id="r1",
            new_version="2",
            promoted=False,
        )
    # Trained 10 minutes ago: still within the 15-minute cooldown.
    assert claim(engine, W + timedelta(minutes=15), NOW + timedelta(minutes=20)) is None
    later = claim(engine, W + timedelta(minutes=25), NOW + timedelta(minutes=26))
    assert later is not None and later != first


def test_failed_claim_frees_cooldown(engine):
    first = claim(engine, W, NOW)
    with engine.begin() as conn:
        assert mark_failed(conn, first, NOW, "submit_failed")
    failed = event(engine, first)
    assert failed["state"] == "failed"
    assert failed["reasons"] == ["drift_above_threshold", "submit_failed"]
    assert claim(engine, W + timedelta(minutes=5), NOW + timedelta(minutes=1)) is not None


def test_stale_claim_does_not_block(engine):
    """A training run that died without reporting must not stop retraining for good."""
    first = claim(engine, W, NOW)
    assert first is not None
    assert claim(engine, W + timedelta(minutes=5), NOW + timedelta(minutes=59)) is None
    late = NOW + CLAIM_EXPIRY + timedelta(minutes=1)
    assert claim(engine, W + timedelta(minutes=60), late) is not None


def test_same_window_claimed_once(engine):
    first = claim(engine, W, NOW, reasons=["drift_above_threshold", "digit_fail"])
    row = event(engine, first)
    assert row["state"] == "claimed"
    assert row["reasons"] == ["drift_above_threshold", "digit_fail"]
    with engine.begin() as conn:
        mark_failed(conn, first, NOW, "training_failed")
    # Long after the cooldown and with the event failed, the window still has its event.
    assert claim(engine, W, NOW + timedelta(hours=3)) is None
    assert len(events(engine)) == 1


def test_mark_only_moves_a_claimed_event(engine):
    first = claim(engine, W, NOW)
    with engine.begin() as conn:
        assert mark_failed(conn, first, NOW, "submit_failed")
        assert not mark_trained(conn, first, NOW, run_id="r", new_version="2", promoted=True)
        assert not mark_failed(conn, first, NOW, "training_failed")
        assert not mark_failed(conn, 999, NOW, "training_failed")
    assert event(engine, first)["reasons"] == ["drift_above_threshold", "submit_failed"]


# --- released labels only -----------------------------------------------------------------


def release(engine, posting_id, *, released_at, label=0, marking=0, is_injected=0):
    with engine.begin() as conn:
        conn.execute(
            tables.ground_truth.insert(),
            {
                "posting_id": posting_id,
                "label": label,
                "marking": marking,
                "is_injected": is_injected,
                "sent_at": released_at - timedelta(seconds=LABEL_DELAY),
                "released_at": released_at,
            },
        )


def audited_population(engine, stream, cutoff):
    """Twelve stored 2024 entries: eight released by ``cutoff`` (two of them label 1, one of
    those injected), two released after it, two without ground truth. Returns
    ``(released, unreleased, marking_of)``."""
    entries = stream[:12]
    ids = [score(engine, e, cutoff - timedelta(minutes=10)) for e in entries]
    released, later, unlabelled = ids[:8], ids[8:10], ids[10:]
    marking_of = {released[0]: 3, released[1]: 1}
    for posting_id in released:
        marking = marking_of.get(posting_id, 0)
        release(
            engine,
            posting_id,
            released_at=cutoff - timedelta(seconds=1) if posting_id != released[2] else cutoff,
            label=int(marking > 0),
            marking=marking,
            is_injected=int(posting_id == released[1]),
        )
    for posting_id in later:
        release(engine, posting_id, released_at=cutoff + timedelta(seconds=1))
    return set(released), set(later) | set(unlabelled), marking_of


def test_only_released_labels_enter_training(engine, stream):
    released, unreleased, marking_of = audited_population(engine, stream, NOW)
    with engine.connect() as conn:
        lines = released_training_lines(conn, NOW)
    assert list(lines.columns) == [*TRAINING_COLUMNS, "label", "marking"]
    assert set(lines["posting_id"]) == released
    assert not set(lines["posting_id"]) & unreleased
    stored = sum(len(e) for e in stream[:12] if e["posting_id"].iloc[0] in released)
    assert len(lines) == stored  # one row per stored line
    validate_ledger(lines, mode="training")
    for posting_id, marking in marking_of.items():
        entry = lines[lines["posting_id"] == posting_id]
        assert set(entry["label"]) == {1} and set(entry["marking"]) == {marking}
    clean = lines[~lines["posting_id"].isin(marking_of)]
    assert set(clean["label"]) == {0} and set(clean["marking"]) == {0}


def test_no_released_labels_gives_empty_lines_with_the_columns(engine):
    with engine.connect() as conn:
        lines = released_training_lines(conn, NOW)
    assert lines.empty
    assert list(lines.columns) == [*TRAINING_COLUMNS, "label", "marking"]


# --- the monitoring run decides, claims and submits -------------------------------------


def test_monitoring_submits_once_per_window(engine, run_once):
    drifted(engine, digit="fail")
    submitted: list[int] = []
    first = run_once(engine, NOW, submit_training=submitted.append)
    second = run_once(engine, NOW + timedelta(minutes=1), submit_training=submitted.append)
    (row,) = events(engine)
    assert submitted == [row["id"]]
    assert (first.retraining_event, second.retraining_event) == (row["id"], None)
    assert row["state"] == "claimed"
    assert row["reasons"] == ["drift_above_threshold", "digit_fail"]
    assert pd.Timestamp(row["window_end"]).tz_localize(None) == pd.Timestamp(W).tz_localize(None)


def test_monitoring_without_trigger_claims_nothing(engine, run_once):
    drifted(engine, drift=0.1)
    submitted: list[int] = []
    result = run_once(engine, NOW, submit_training=submitted.append)
    assert (result.retraining_event, submitted, events(engine)) == (None, [], [])


def test_submit_failure_marks_event_failed(engine, run_once):
    drifted(engine)

    def refuse(event_id):
        raise RuntimeError("Prefect API unreachable")

    result = run_once(engine, NOW, submit_training=refuse)  # the monitoring run does not fail
    (row,) = events(engine)
    assert result.retraining_event == row["id"]
    assert row["state"] == "failed" and row["finished_at"] is not None
    assert row["reasons"] == ["drift_above_threshold", "submit_failed"]


def test_default_submission_starts_the_training_deployment(monkeypatch):
    from jerisk import flows_runner
    from jerisk.monitoring import flow as flow_module

    calls = []
    monkeypatch.setattr(
        flow_module, "run_deployment", lambda name, **kwargs: calls.append((name, kwargs))
    )
    flow_module.submit_training_deployment(7)
    ((name, kwargs),) = calls
    assert name == f"training_flow/{flows_runner.DEPLOYMENT}"
    assert kwargs["parameters"] == {"retraining_event_id": 7}
    assert kwargs["timeout"] == 0  # never wait for training in the monitoring slot
    assert kwargs["as_subflow"] is False


# --- the training run records its outcome on the event ----------------------------------


@pytest.fixture
def training_env(engine, tmp_path, monkeypatch, prefect_harness):
    """Fresh MLflow store and the SQLite database the training run reads its event from."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.setenv("JERISK_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setenv("JERISK_DATABASE_URL", engine.url.render_as_string(hide_password=False))
    monkeypatch.chdir(tmp_path)
    return engine


def test_training_flow_records_outcome(training_env, stream):
    engine = training_env
    released, unreleased, _ = audited_population(engine, stream, NOW)
    event_id = claim(engine, W, NOW)
    outcome = training_flow(FIXTURE, n_trials=N_TRIALS, retraining_event_id=event_id)
    row = event(engine, event_id)
    assert row["state"] == "trained" and row["finished_at"] is not None
    assert (row["run_id"], row["new_version"], row["promoted"]) == (
        outcome.run_id,
        outcome.version,
        outcome.promoted,
    )
    assert row["reasons"] == ["drift_above_threshold"]
    tags = mlflow.MlflowClient().get_run(outcome.run_id).data.tags
    assert tags["extra_audited_entries"] == str(len(released))
    assert released <= outcome.training_ids
    assert not unreleased & outcome.training_ids


def test_training_failure_marks_event_failed(training_env, stream):
    engine = training_env
    posting_id = score(engine, stream[0], NOW - timedelta(minutes=10))
    release(engine, posting_id, released_at=NOW - timedelta(minutes=1), label=1, marking=0)
    event_id = claim(engine, W, NOW)
    with pytest.raises(DataValidationError):
        training_flow(FIXTURE, n_trials=N_TRIALS, retraining_event_id=event_id)
    row = event(engine, event_id)
    assert row["state"] == "failed" and row["finished_at"] is not None
    assert row["reasons"] == ["drift_above_threshold", "training_failed"]
    assert mlflow.get_experiment_by_name("je-risk-sampling") is None  # nothing was trained


def test_invalid_event_does_not_train(training_env):
    engine = training_env
    with pytest.raises(RetrainingEventInvalid) as unknown:
        training_flow(FIXTURE, n_trials=N_TRIALS, retraining_event_id=999)
    assert unknown.value.code == "retraining_event_invalid"
    event_id = claim(engine, W, NOW)
    with engine.begin() as conn:
        mark_failed(conn, event_id, NOW, "submit_failed")
    with pytest.raises(RetrainingEventInvalid) as not_claimed:
        training_flow(FIXTURE, n_trials=N_TRIALS, retraining_event_id=event_id)
    assert not_claimed.value.code == "retraining_event_invalid"
    assert event(engine, event_id)["reasons"] == ["drift_above_threshold", "submit_failed"]
    assert mlflow.get_experiment_by_name("je-risk-sampling") is None


# --- Postgres: concurrent claims ----------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize("same_window", [True, False], ids=["same_window", "two_windows"])
def test_concurrent_claims_one_winner(same_window):
    """Two monitoring runs claiming at once: the advisory lock lets exactly one win."""
    from test_api_integration import DATABASE_URL

    engine = sa.create_engine(DATABASE_URL)
    # A unique instant in 1990, far from real events and from other runs of this test.
    base = datetime(1990, 1, 1, tzinfo=UTC) + timedelta(minutes=(time.time_ns() // 1000) % 10**7)
    ends = [base, base if same_window else base - timedelta(minutes=5)]
    barrier = threading.Barrier(2)

    def run(window_end):
        with engine.connect() as conn:
            barrier.wait(timeout=30)
            return claim_window(conn, window_end, base, ["drift_above_threshold"])

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(run, ends, timeout=60))
        assert len([r for r in results if r is not None]) == 1
    finally:
        with engine.begin() as conn:
            conn.execute(
                tables.retraining_events.delete().where(
                    tables.retraining_events.c.window_end.in_(set(ends))
                )
            )
        engine.dispose()
