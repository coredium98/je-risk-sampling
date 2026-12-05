"""Task 9b: the retraining rule, its claim and cooldown, and audited-only training data.

The rule mirrors the "Possible manipulation — investigate" population alert. Its drift rows
come from the ``monitoring`` container (Evidently), so these SQLite tests write the monitoring
rows the rule reads directly; ``run_once`` exercises the hook at the end of a monitoring run.
Prefect and the MLflow registry lookup are replaced by ``FakePrefect`` and plain functions,
except in the tests that run ``training_flow`` against a temporary MLflow store.
"""

import json
import ssl
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import mlflow
import pandas as pd
import pytest
import sqlalchemy as sa
from conftest import FIXTURE
from prefect.exceptions import ObjectNotFound
from test_monitoring_metrics import (
    LABEL_DELAY,
    T0,
    bundle,
    engine,
    fill_window,
    model,
    parts,
    run_once,
    score,
    stream,
)

from jerisk.data.schema import TRAINING_COLUMNS, DataValidationError, validate_ledger
from jerisk.monitoring import rules, tables
from jerisk.monitoring.metrics import to_utc
from jerisk.monitoring.rules import (
    ALERT_MAX_AGE,
    ALERT_MIN_ENTRIES,
    ALERT_PREVIOUS_WINDOW,
    CLAIM_EXPIRY,
    CLAIM_LOCK_KEY,
    COOLDOWN,
    MAX_ATTEMPTS,
    ClaimedEvent,
    NoReleasedLabels,
    RetrainingEventRefused,
    claim_window,
    decide_and_claim,
    mark_failed,
    mark_submitted,
    mark_trained,
    released_training_lines,
    should_retrain,
    take_ownership,
)
from jerisk.training.flow import training_flow

# Fixtures imported from test_monitoring_metrics, used as test arguments below.
FIXTURES = (bundle, engine, model, parts, run_once, stream)

W = T0  # the window judged by most tests (a 5-minute boundary)
NOW = W + timedelta(minutes=2)
N_TRIALS = 2
TRANSIENT_DB = sa.exc.OperationalError("SELECT 1", {}, Exception("connection refused"))


# --- seeding the rows the rule reads ------------------------------------------------------


def seed_window_rows(
    conn,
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


def seed_window(engine, end: datetime, **kwargs):
    """A data pass at ``end``; its drift row unless ``drift`` is None; optional digit row.

    ``performance`` also writes its performance pass, so a monitoring run leaves it alone.
    """
    with engine.begin() as conn:
        seed_window_rows(conn, end, **kwargs)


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


def drifted(engine, drift=0.5, *, end=W, version="1", **kwargs):
    """Two consecutive windows of ``version``, the latest drifted above a 0.3 threshold."""
    seed_window(engine, end - timedelta(minutes=5), drift=0.1, version=version)
    seed_window(engine, end, drift=drift, version=version, **kwargs)
    seed_threshold(engine, version=version)


def decide(engine, now=NOW):
    with engine.connect() as conn:
        return should_retrain(conn, now)


def claim(engine, window_end, at, reasons=("drift_above_threshold",)):
    """Claim ``window_end`` with the claim's clock reading ``at``."""
    with engine.connect() as conn:
        claimed = claim_window(conn, window_end, list(reasons), clock=lambda: at)
    return None if claimed is None else claimed.id


def start(engine, event_id, at, flow_run_id="run-1"):
    """The worker takes ownership of the event, with the clock reading ``at``."""
    row = event(engine, event_id)
    with engine.begin() as conn:
        return take_ownership(
            conn, event_id, to_utc(row["claimed_at"]), row["attempt"], flow_run_id, clock=lambda: at
        )


def train_event(engine, event_id, at, *, run_id="r", new_version="2", promoted=False):
    """Move a claimed event through ``training`` to ``trained``, dated ``at``."""
    assert start(engine, event_id, at)
    with engine.begin() as conn:
        assert mark_trained(
            conn,
            event_id,
            flow_run_id="run-1",
            run_id=run_id,
            new_version=new_version,
            promoted=promoted,
            clock=lambda: at,
        )


def rows(engine, table):
    with engine.connect() as conn:
        return conn.execute(sa.select(table)).mappings().all()


def events(engine):
    e = tables.retraining_events
    with engine.connect() as conn:
        return conn.execute(sa.select(e).order_by(e.c.id)).mappings().all()


def event(engine, event_id):
    (row,) = [e for e in events(engine) if e["id"] == event_id]
    return row


def decision_errors(engine):
    return rows(engine, tables.retraining_decision_errors)


def http_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://prefect/api/deployments/x/create_flow_run")
    return httpx.HTTPStatusError(
        str(status), request=request, response=httpx.Response(status, request=request)
    )


class FakePrefect:
    """The training deployment: one flow run per idempotency key, as the Prefect server does.

    ``before`` errors are raised before the run is created (nothing accepted); ``after`` errors
    after it (the run exists, the reply is lost)."""

    def __init__(self):
        self.runs: dict[str, str] = {}
        self.states: dict[str, str] = {}
        self.calls: list[ClaimedEvent] = []
        self.before: list[Exception] = []
        self.after: list[Exception] = []

    def submit(self, claimed: ClaimedEvent) -> str:
        from jerisk.monitoring.flow import training_idempotency_key

        self.calls.append(claimed)
        if self.before:
            raise self.before.pop(0)
        key = training_idempotency_key(claimed)
        if key not in self.runs:
            self.runs[key] = f"run-{len(self.runs) + 1}"
            self.states[self.runs[key]] = "SCHEDULED"
        if self.after:
            raise self.after.pop(0)
        return self.runs[key]

    def state(self, flow_run_id: str) -> str | None:
        return self.states.get(flow_run_id)


def no_version(event_id, claimed_at):
    return None


def step(engine, prefect, at, find_version=no_version):
    """``retraining_step`` with the clock reading ``at``; the event id claimed, if any."""
    from jerisk.monitoring.flow import retraining_step

    return retraining_step(
        engine,
        prefect.submit,
        clock=lambda: at,
        read_flow_run_state=prefect.state,
        find_event_version=find_version,
    )


def hooks(prefect, at, find_version=no_version):
    """The retraining keyword arguments of ``run_once``."""
    return {
        "submit_training": prefect.submit,
        "retraining_clock": lambda: at,
        "read_flow_run_state": prefect.state,
        "find_event_version": find_version,
    }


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


# --- finding 1: the decision is made at claim time, inside the lock ----------------------


def test_decide_and_claim_judges_at_the_claim_clock(engine):
    drifted(engine)
    with engine.connect() as conn:
        decision, claimed = decide_and_claim(conn, clock=lambda: NOW)
    assert decision.trigger and claimed is not None
    row = event(engine, claimed.id)
    assert (row["state"], row["attempt"]) == ("claimed", 1)
    assert to_utc(row["claimed_at"]) == NOW == claimed.claimed_at
    assert claimed.attempt == 1


def test_measurement_expired_by_claim_time_is_not_claimed(engine):
    """The window was fresh when the run started, but stale when the claim is decided."""
    drifted(engine)
    assert decide(engine, NOW).trigger
    prefect = FakePrefect()
    assert step(engine, prefect, W + ALERT_MAX_AGE + timedelta(microseconds=1)) is None
    assert (events(engine), prefect.calls) == ([], [])


def test_newer_normal_measurement_by_claim_time_is_not_claimed(engine):
    """A newer normal window measured after the run started clears the decision."""
    drifted(engine)
    seed_window(engine, W + timedelta(minutes=5), drift=0.1)
    assert decide(engine, NOW).trigger  # at the run's start the newer window did not exist yet
    prefect = FakePrefect()
    assert step(engine, prefect, W + timedelta(minutes=6)) is None
    assert (events(engine), prefect.calls) == ([], [])


# --- the claim and the cooldown -----------------------------------------------------------


def test_cooldown_blocks_second_claim(engine):
    first = claim(engine, W, NOW)
    assert first is not None
    assert claim(engine, W + timedelta(minutes=5), NOW + timedelta(minutes=5)) is None
    train_event(engine, first, NOW + timedelta(minutes=10))
    # Trained 10 minutes ago: still within the 15-minute cooldown.
    assert claim(engine, W + timedelta(minutes=15), NOW + timedelta(minutes=20)) is None
    later = claim(engine, W + timedelta(minutes=25), NOW + timedelta(minutes=26))
    assert later is not None and later != first


@pytest.mark.parametrize("state", ["submitted", "training"])
def test_submitted_and_training_events_block_like_claimed(engine, state):
    first = claim(engine, W, NOW)
    with engine.begin() as conn:
        conn.execute(tables.retraining_events.update().values(state=state, flow_run_id="run-1"))
    assert claim(engine, W + timedelta(minutes=5), NOW + timedelta(minutes=59)) is None
    assert claim(engine, W + timedelta(minutes=60), NOW + CLAIM_EXPIRY) is not None
    assert event(engine, first)["state"] == state


def test_failed_event_within_cooldown_blocks(engine):
    """Owner decision 2026-12-05: a failed event blocks for the cooldown, like a trained one."""
    first = claim(engine, W, NOW)
    with engine.begin() as conn:
        assert mark_failed(conn, first, "submit_failed", clock=lambda: NOW)
    failed = event(engine, first)
    assert failed["state"] == "failed" and failed["finished_at"] is not None
    assert failed["reasons"] == ["drift_above_threshold", "submit_failed"]
    assert claim(engine, W + timedelta(minutes=5), NOW + timedelta(minutes=1)) is None
    assert claim(engine, W + timedelta(minutes=10), NOW + COOLDOWN - timedelta(seconds=1)) is None
    # A failure dated after the claim's clock blocks too (no upper bound).
    with engine.begin() as conn:
        conn.execute(
            tables.retraining_events.update().values(finished_at=NOW + timedelta(seconds=30))
        )
    assert claim(engine, W + timedelta(minutes=15), NOW) is None


def test_failed_event_at_or_beyond_cooldown_does_not_block(engine):
    first = claim(engine, W, NOW)
    with engine.begin() as conn:
        mark_failed(conn, first, "training_failed", clock=lambda: NOW)
    assert claim(engine, W + timedelta(minutes=5), NOW + COOLDOWN) is not None  # strict >
    with engine.begin() as conn:
        conn.execute(tables.retraining_events.delete())
    first = claim(engine, W, NOW)
    with engine.begin() as conn:
        mark_failed(conn, first, "no_released_labels", clock=lambda: NOW)
    assert claim(engine, W + timedelta(minutes=5), NOW + COOLDOWN + timedelta(minutes=1))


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
        mark_failed(conn, first, "training_failed", clock=lambda: NOW)
    # Long after the cooldown and with the event failed, the window still has its event.
    assert claim(engine, W, NOW + timedelta(hours=3)) is None
    assert len(events(engine)) == 1


def test_mark_only_moves_an_event_in_the_expected_state(engine):
    first = claim(engine, W, NOW)
    with engine.begin() as conn:
        assert not mark_trained(  # trained only from training, by its own flow run
            conn,
            first,
            flow_run_id="run-1",
            clock=lambda: NOW,
            run_id="r",
            new_version="2",
            promoted=True,
        )
        assert mark_failed(conn, first, "submit_failed", clock=lambda: NOW)
        assert not mark_failed(conn, first, "training_failed", clock=lambda: NOW)
        assert not mark_failed(conn, 999, "training_failed", clock=lambda: NOW)
    assert event(engine, first)["reasons"] == ["drift_above_threshold", "submit_failed"]


def test_claim_at_exact_cooldown_and_expiry_boundaries(engine):
    """Strict ``>``: an event exactly ``COOLDOWN`` / ``CLAIM_EXPIRY`` old no longer blocks."""
    claim(engine, W, NOW)
    assert claim(engine, W + timedelta(minutes=5), NOW + CLAIM_EXPIRY) is not None
    with engine.begin() as conn:
        conn.execute(tables.retraining_events.delete())
    first = claim(engine, W, NOW)
    train_event(engine, first, NOW)
    assert claim(engine, W + timedelta(minutes=5), NOW + COOLDOWN - timedelta(seconds=1)) is None
    assert claim(engine, W + timedelta(minutes=10), NOW + COOLDOWN) is not None


def test_event_finished_after_the_runs_now_blocks(engine):
    """Training that finished while a monitoring run was busy still starts the cooldown."""
    first = claim(engine, W, NOW - timedelta(minutes=30))
    train_event(engine, first, NOW + timedelta(seconds=30))
    assert claim(engine, W + timedelta(minutes=5), NOW) is None


def test_event_claimed_after_the_runs_now_blocks(engine):
    """A concurrent run that claimed with a later clock still blocks this claim."""
    assert claim(engine, W, NOW + timedelta(seconds=10)) is not None
    assert claim(engine, W + timedelta(minutes=5), NOW) is None


def test_claim_records_the_claim_clock(engine):
    event_id = claim(engine, W, NOW + timedelta(minutes=3))
    claimed_at = pd.Timestamp(event(engine, event_id)["claimed_at"]).tz_localize(None)
    assert claimed_at == pd.Timestamp(NOW + timedelta(minutes=3)).tz_localize(None)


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
    prefect = FakePrefect()
    later = NOW + timedelta(minutes=1)
    first = run_once(engine, NOW, **hooks(prefect, NOW))
    second = run_once(engine, later, **hooks(prefect, later))
    (row,) = events(engine)
    assert [c.id for c in prefect.calls] == [row["id"]]
    assert prefect.calls[0].claimed_at == to_utc(row["claimed_at"])
    assert prefect.calls[0].attempt == 1
    assert (first.retraining_event, second.retraining_event) == (row["id"], None)
    assert (row["state"], row["flow_run_id"]) == ("submitted", "run-1")
    assert to_utc(row["submitted_at"]) == NOW
    assert row["reasons"] == ["drift_above_threshold", "digit_fail"]
    assert pd.Timestamp(row["window_end"]).tz_localize(None) == pd.Timestamp(W).tz_localize(None)


def test_monitoring_without_trigger_claims_nothing(engine, run_once):
    drifted(engine, drift=0.1)
    prefect = FakePrefect()
    result = run_once(engine, NOW, **hooks(prefect, NOW))
    assert (result.retraining_event, prefect.calls, events(engine)) == (None, [], [])


# --- finding 2: submission with reconciliation ------------------------------------------


@pytest.mark.parametrize(
    "refusal",
    [
        lambda: ObjectNotFound(http_exc=http_error(404)),
        lambda: http_error(422),
        lambda: http_error(403),
    ],
    ids=["deployment_missing", "422", "403"],
)
def test_definitive_refusal_marks_submit_failed(engine, run_once, refusal):
    drifted(engine)
    prefect = FakePrefect()
    prefect.before.append(refusal())
    result = run_once(engine, NOW, **hooks(prefect, NOW))  # the monitoring run does not fail
    (row,) = events(engine)
    assert result.retraining_event == row["id"]
    assert row["state"] == "failed" and row["finished_at"] is not None
    assert row["reasons"] == ["drift_above_threshold", "submit_failed"]


@pytest.mark.parametrize(
    "outage",
    [
        lambda: httpx.ConnectError("connection refused"),
        lambda: httpx.ReadTimeout("timed out"),
        lambda: http_error(503),
        lambda: http_error(408),
        lambda: http_error(429),
    ],
    ids=["connect", "timeout", "503", "408", "429"],
)
def test_server_down_at_submission_leaves_the_event_claimed(engine, outage):
    drifted(engine)
    prefect = FakePrefect()
    prefect.before.append(outage())
    event_id = step(engine, prefect, NOW)
    row = event(engine, event_id)
    assert (row["state"], row["flow_run_id"], prefect.runs) == ("claimed", None, {})
    # The next run submits the claimed event, with the same key.
    assert step(engine, prefect, NOW + timedelta(minutes=2)) is None
    row = event(engine, event_id)
    assert (row["state"], row["flow_run_id"]) == ("submitted", "run-1")
    assert len(prefect.runs) == 1 and len(prefect.calls) == 2


def lose_claim_reply(monkeypatch):
    """``decide_and_claim`` commits, then its reply is lost (a transient error)."""
    from jerisk.monitoring import flow as flow_module

    real = flow_module.decide_and_claim

    def committed_then_lost(conn, **kwargs):
        real(conn, **kwargs)
        raise TRANSIENT_DB

    monkeypatch.setattr(flow_module, "decide_and_claim", committed_then_lost)
    return real


def test_lost_claim_reply_is_submitted_once(engine, monkeypatch):
    """The claim committed but its reply was lost; the submission is down too. The next run
    sees the event ``claimed`` and submits it once."""
    from jerisk.monitoring import flow as flow_module

    drifted(engine)
    real = lose_claim_reply(monkeypatch)
    prefect = FakePrefect()
    prefect.before.append(httpx.ConnectError("connection refused"))
    step(engine, prefect, NOW)
    (row,) = events(engine)
    assert row["state"] == "claimed"
    monkeypatch.setattr(flow_module, "decide_and_claim", real)
    step(engine, prefect, NOW + timedelta(minutes=2))
    step(engine, prefect, NOW + timedelta(minutes=4))
    (row,) = events(engine)
    assert (row["state"], len(prefect.runs)) == ("submitted", 1)


def test_lost_claim_reply_is_submitted_by_the_reconciliation_pass(engine, monkeypatch):
    """With Prefect up, the committed claim is submitted by the same run's reconciliation."""
    drifted(engine)
    lose_claim_reply(monkeypatch)
    prefect = FakePrefect()
    assert step(engine, prefect, NOW) is None  # the claim's reply was lost
    (row,) = events(engine)
    assert row["state"] == "submitted"
    assert len(prefect.runs) == 1 and len(prefect.calls) == 1


def test_accepted_submission_with_lost_reply_gives_one_run(engine):
    drifted(engine)
    prefect = FakePrefect()
    prefect.after.append(httpx.ReadTimeout("reply lost"))
    event_id = step(engine, prefect, NOW)
    assert event(engine, event_id)["state"] == "claimed"
    assert len(prefect.runs) == 1  # the server created the run
    step(engine, prefect, NOW + timedelta(minutes=2))
    row = event(engine, event_id)
    assert (row["state"], row["flow_run_id"]) == ("submitted", "run-1")
    assert len(prefect.runs) == 1 and len(prefect.calls) == 2


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("client bug"),
        httpx.UnsupportedProtocol("scheme"),
        httpx.LocalProtocolError("bad headers"),
        httpx.ConnectError("TLS"),
    ],
)
def test_permanent_submission_error_is_recorded_once(engine, failure):
    if isinstance(failure, httpx.ConnectError):
        failure.__cause__ = ssl.SSLCertVerificationError("untrusted")
    drifted(engine)
    prefect = FakePrefect()
    prefect.before.append(failure)
    step(engine, prefect, NOW)
    step(engine, prefect, NOW + timedelta(minutes=2))
    (row,) = events(engine)
    assert (row["state"], row["reasons"][-1], len(prefect.calls)) == ("failed", "submit_failed", 1)


@pytest.mark.parametrize("transient", [True, False], ids=["transient", "permanent"])
def test_failed_mark_after_refused_submission(engine, run_once, monkeypatch, caplog, transient):
    """A transient failure to mark ``submit_failed`` is logged and the run completes; a
    permanent one is logged and fails the run at the end, after the passes."""
    from jerisk.monitoring import flow as flow_module

    drifted(engine)
    prefect = FakePrefect()
    prefect.before.append(http_error(422))

    def broken_mark(*args, **kwargs):
        if transient:
            raise TRANSIENT_DB
        raise RuntimeError("database refused the update")

    monkeypatch.setattr(flow_module, "mark_failed", broken_mark)
    if transient:
        result = run_once(engine, NOW, **hooks(prefect, NOW))
        (row,) = events(engine)
        assert result.retraining_event == row["id"]
    else:
        with pytest.raises(RuntimeError, match="database refused the update"):
            run_once(engine, NOW, **hooks(prefect, NOW))
        (row,) = events(engine)
    assert row["state"] == "claimed"
    assert "stays claimed" in caplog.text


def test_expired_claimed_event_is_marked_claim_expired(engine):
    event_id = claim(engine, W, NOW)
    prefect = FakePrefect()
    step(engine, prefect, NOW + CLAIM_EXPIRY)
    row = event(engine, event_id)
    assert row["state"] == "failed"
    assert row["reasons"] == ["drift_above_threshold", "claim_expired"]
    assert prefect.calls == []


def test_write_is_retried_once_after_a_transient_error(engine):
    from jerisk.monitoring.flow import write_retrying_once

    calls = []

    def flaky(conn):
        calls.append(conn)
        if len(calls) == 1:
            raise TRANSIENT_DB
        return True

    assert write_retrying_once(engine, flaky) is True
    assert len(calls) == 2


def test_permanent_write_error_is_not_retried(engine):
    from jerisk.monitoring.flow import write_retrying_once

    calls = []

    def broken(conn):
        calls.append(conn)
        raise RuntimeError("bug")

    with pytest.raises(RuntimeError, match="bug"):
        write_retrying_once(engine, broken)
    assert len(calls) == 1


def test_default_submission_starts_the_training_deployment(monkeypatch):
    from types import SimpleNamespace

    from jerisk import flows_runner
    from jerisk.monitoring import flow as flow_module

    calls = []

    def fake_run_deployment(name, **kwargs):
        calls.append((name, kwargs))
        return SimpleNamespace(id="6f1c0d2e-0000-0000-0000-000000000007")

    monkeypatch.setattr(flow_module, "run_deployment", fake_run_deployment)
    claimed_at = datetime(2026, 12, 5, 9, 30, 1, 234567, tzinfo=UTC)
    flow_run_id = flow_module.submit_training_deployment(ClaimedEvent(7, claimed_at, 2))
    assert flow_run_id == "6f1c0d2e-0000-0000-0000-000000000007"
    ((name, kwargs),) = calls
    assert name == f"training_flow/{flows_runner.DEPLOYMENT}"
    assert kwargs["parameters"] == {
        "retraining_event_id": 7,
        "claimed_at": "2026-12-05T09:30:01.234567+00:00",
        "attempt": 2,
    }
    assert kwargs["timeout"] == 0  # never wait for training in the monitoring slot
    assert kwargs["as_subflow"] is False
    # Unique across database resets (claimed_at) and across attempts of one event.
    assert kwargs["idempotency_key"] == "retraining-event-7-20261205T093001234567Z-2"


# --- findings 4 and 5: training reconciliation -------------------------------------------


def submitted_event(engine, prefect, at=NOW):
    """A claimed and submitted event; its id."""
    event_id = claim(engine, W, at)
    step(engine, prefect, at)
    assert event(engine, event_id)["state"] == "submitted"
    return event_id


def test_reconciliation_waits_while_the_flow_run_is_running(engine):
    prefect = FakePrefect()
    event_id = submitted_event(engine, prefect)
    prefect.states["run-1"] = "RUNNING"
    step(engine, prefect, NOW + timedelta(minutes=10))
    assert event(engine, event_id)["state"] == "submitted"


def test_reconciliation_records_trained_from_the_registry(engine):
    from jerisk.monitoring.flow import RegistryOutcome

    prefect = FakePrefect()
    event_id = submitted_event(engine, prefect)
    with engine.begin() as conn:
        conn.execute(tables.retraining_events.update().values(state="training", run_id="r9"))
    prefect.states["run-1"] = "FAILED"

    def found(eid, claimed_at):
        assert (eid, claimed_at) == (event_id, NOW)
        return RegistryOutcome(run_id="r9", version="4", promoted=True)

    step(engine, prefect, NOW + timedelta(minutes=10), find_version=found)
    row = event(engine, event_id)
    assert (row["state"], row["run_id"], row["new_version"], row["promoted"]) == (
        "trained",
        "r9",
        "4",
        True,
    )
    assert to_utc(row["finished_at"]) == NOW + timedelta(minutes=10)


def test_reconciliation_marks_training_lost(engine):
    """``training_lost`` needs the worker's final check before registration
    (``registering_at``): only then may a version have been registered."""
    prefect = FakePrefect()
    event_id = submitted_event(engine, prefect)
    with engine.begin() as conn:
        conn.execute(
            tables.retraining_events.update().values(
                state="training", run_id="r9", registering_at=NOW
            )
        )
    prefect.states["run-1"] = "CRASHED"
    step(engine, prefect, NOW + timedelta(minutes=10))
    row = event(engine, event_id)
    assert row["state"] == "failed"
    assert row["reasons"] == ["drift_above_threshold", "training_lost"]


def test_reconciliation_resubmits_a_training_event_without_an_mlflow_run(engine):
    """Finding N3: a ``training`` event whose run ended before the first ownership check
    recorded an MLflow run selected and registered nothing: it is resubmitted like
    ``submitted``, up to ``MAX_ATTEMPTS``, then ``retries_exhausted``."""
    prefect = FakePrefect()
    event_id = submitted_event(engine, prefect)
    for attempt in (2, 3):
        with engine.begin() as conn:
            conn.execute(tables.retraining_events.update().values(state="training"))
        prefect.states[event(engine, event_id)["flow_run_id"]] = "CRASHED"
        step(engine, prefect, NOW + timedelta(minutes=attempt))
        row = event(engine, event_id)
        assert (row["state"], row["attempt"], row["run_id"]) == ("submitted", attempt, None)
        assert to_utc(row["claimed_at"]) == NOW
    with engine.begin() as conn:
        conn.execute(tables.retraining_events.update().values(state="training"))
    prefect.states["run-3"] = "CRASHED"
    step(engine, prefect, NOW + timedelta(minutes=4))
    row = event(engine, event_id)
    assert row["state"] == "failed"
    assert row["reasons"] == ["drift_above_threshold", "retries_exhausted"]


def test_reconciliation_resubmits_up_to_max_attempts(engine):
    """A terminal run that left the event ``submitted`` (a transient worker failure, or a run
    that never started) is resubmitted with the next attempt, up to ``MAX_ATTEMPTS``."""
    assert MAX_ATTEMPTS == 3
    prefect = FakePrefect()
    event_id = submitted_event(engine, prefect)
    for attempt in (2, 3):
        prefect.states[event(engine, event_id)["flow_run_id"]] = "FAILED"
        step(engine, prefect, NOW + timedelta(minutes=attempt))
        row = event(engine, event_id)
        assert (row["state"], row["attempt"]) == ("submitted", attempt)
        assert row["flow_run_id"] == f"run-{attempt}"
        assert to_utc(row["claimed_at"]) == NOW  # the cutoff never changes
    assert [c.attempt for c in prefect.calls] == [1, 2, 3]
    prefect.states["run-3"] = "COMPLETED"
    step(engine, prefect, NOW + timedelta(minutes=4))
    row = event(engine, event_id)
    assert row["state"] == "failed"
    assert row["reasons"] == ["drift_above_threshold", "retries_exhausted"]


def test_reconciliation_marks_an_expired_submitted_event(engine):
    prefect = FakePrefect()
    event_id = submitted_event(engine, prefect)
    step(engine, prefect, NOW + CLAIM_EXPIRY)  # the run never started
    row = event(engine, event_id)
    assert row["state"] == "failed"
    assert row["reasons"] == ["drift_above_threshold", "claim_expired"]


def test_resubmission_that_writes_nothing_is_not_logged_as_resubmitted(engine, monkeypatch, caplog):
    """Finding M1: the conditional ``resubmit`` may match nothing (a concurrent change); the
    log then says so instead of announcing the next attempt."""
    from jerisk.monitoring import flow as flow_module

    prefect = FakePrefect()
    event_id = submitted_event(engine, prefect)
    prefect.states["run-1"] = "FAILED"
    monkeypatch.setattr(flow_module, "resubmit", lambda *args, **kwargs: False)
    with caplog.at_level("INFO", logger="jerisk.monitoring.flow"):
        step(engine, prefect, NOW + timedelta(minutes=5))
    assert "attempt 2 resubmitted" not in caplog.text
    assert any(
        r.levelname == "WARNING" and "not resubmitted" in r.getMessage() for r in caplog.records
    )
    row = event(engine, event_id)
    assert (row["state"], row["attempt"]) == ("submitted", 1)


def test_permanent_state_read_error_leaves_the_event_and_is_reported_once(engine):
    """R1 option 2: a permanent error reading the flow run state of a non-expired attempt
    concerns Prefect, not the event: it is logged, appended to ``errors`` once, and the event
    is left; once the attempt expires, the usual expiry settles it."""
    from jerisk.monitoring.flow import reconcile_training

    prefect = FakePrefect()
    event_id = submitted_event(engine, prefect)

    def denied(flow_run_id):
        raise http_error(403)

    errors = []
    reconcile_training(
        engine,
        clock=lambda: NOW + timedelta(minutes=5),
        read_state=denied,
        find_version=no_version,
        errors=errors,
    )
    assert [type(e) for e in errors] == [httpx.HTTPStatusError]
    row = event(engine, event_id)
    assert (row["state"], row["reasons"]) == ("submitted", ["drift_above_threshold"])
    assert row["state_read_error"] == "prefect_state_unreadable"
    errors = []
    reconcile_training(
        engine,
        clock=lambda: NOW + timedelta(minutes=7),
        read_state=lambda _: pytest.fail("permanent read repeated"),
        find_version=no_version,
        errors=errors,
    )
    assert errors == []
    reconcile_training(
        engine,
        clock=lambda: NOW + CLAIM_EXPIRY,
        read_state=denied,
        find_version=no_version,
        errors=errors,
    )
    assert errors == []  # an expired attempt is not read from Prefect
    assert event(engine, event_id)["reasons"] == ["drift_above_threshold", "claim_expired"]


def test_missing_flow_run_counts_as_terminal(engine):
    prefect = FakePrefect()
    event_id = submitted_event(engine, prefect)
    prefect.states.clear()  # the Prefect database was reset
    step(engine, prefect, NOW + timedelta(minutes=3))
    assert event(engine, event_id)["attempt"] == 2


# --- per-attempt claim expiry (owner decision 2026-12-05) --------------------------------


def resubmit_at(engine, event_id, at):
    """Reconciliation's resubmission of the event's current attempt, dated ``at``."""
    row = event(engine, event_id)
    with engine.begin() as conn:
        assert rules.resubmit(conn, event_id, row["state"], row["attempt"], clock=lambda: at)


def test_resubmitted_attempt_expires_from_its_resubmission(engine):
    """Attempt 2 resubmitted 55 minutes after the claim may still take ownership 10 minutes
    later: expiry counts from the attempt (its submission, else its resubmission)."""
    event_id = claim(engine, W, NOW)
    with engine.begin() as conn:
        assert mark_submitted(conn, event_id, 1, "run-1", clock=lambda: NOW)
    resubmit_at(engine, event_id, NOW + timedelta(minutes=55))
    row = event(engine, event_id)
    assert (row["state"], row["attempt"], row["submitted_at"]) == ("claimed", 2, None)
    assert to_utc(row["attempt_started_at"]) == NOW + timedelta(minutes=55)
    assert to_utc(row["claimed_at"]) == NOW  # the label cutoff is unchanged
    assert start(engine, event_id, NOW + timedelta(minutes=65), flow_run_id="run-2")
    assert event(engine, event_id)["state"] == "training"


def test_submission_does_not_restart_the_attempt_clock(engine):
    """Owner decision 2026-12-05 (wave 5): each attempt has 60 minutes in total from its
    creation (``attempt_started_at``); submitting it one minute later does not reset that."""
    event_id = claim(engine, W, NOW)
    with engine.begin() as conn:
        assert mark_submitted(conn, event_id, 1, "run-1", clock=lambda: NOW)
    resubmit_at(engine, event_id, NOW + timedelta(minutes=55))
    with engine.begin() as conn:
        assert mark_submitted(conn, event_id, 2, "run-2", clock=lambda: NOW + timedelta(minutes=56))
    assert start(engine, event_id, NOW + timedelta(minutes=114), flow_run_id="run-2")
    with engine.begin() as conn:
        assert rules.confirm_ownership(
            conn, event_id, "run-2", "r", clock=lambda: NOW + timedelta(minutes=114)
        )
        assert not rules.confirm_ownership(
            conn, event_id, "run-2", "r", final=True, clock=lambda: NOW + timedelta(minutes=115)
        )


def test_attempt_created_50_minutes_ago_and_just_submitted_expires_in_10_minutes(engine):
    """An attempt created 50 minutes ago and submitted 5 minutes ago is refused with
    ``claim_expired`` 11 minutes later: the submission does not extend the attempt."""
    created = NOW
    event_id = claim(engine, W, created)
    submitted = created + timedelta(minutes=45)
    with engine.begin() as conn:
        assert mark_submitted(conn, event_id, 1, "run-1", clock=lambda: submitted)
    late = created + timedelta(minutes=50 + 11)
    assert not start(engine, event_id, late)
    with engine.begin() as conn:
        code = rules.refusal_code(conn, event_id, created, 1, clock=lambda: late)
    assert code == "claim_expired"
    row = event(engine, event_id)
    assert row["reasons"] == ["drift_above_threshold", "claim_expired"]


def test_submitted_attempt_is_marked_claim_expired_from_its_creation(engine):
    """Reconciliation's expiry mark and the cooldown's blocking rule use the same anchor."""
    prefect = FakePrefect()
    event_id = claim(engine, W, NOW)
    with engine.begin() as conn:
        assert mark_submitted(conn, event_id, 1, "run-1", clock=lambda: NOW + timedelta(minutes=50))
    prefect.states["run-1"] = "SCHEDULED"
    at = NOW + CLAIM_EXPIRY
    with engine.connect() as conn:
        assert event_id not in [b.id for b in rules.blocking_events(conn, at)]
    step(engine, prefect, at)
    row = event(engine, event_id)
    assert (row["state"], row["reasons"]) == ("failed", ["drift_above_threshold", "claim_expired"])


def test_cooldown_and_reconciliation_count_expiry_per_attempt(engine):
    prefect = FakePrefect()
    event_id = submitted_event(engine, prefect)
    resubmit_at(engine, event_id, NOW + timedelta(minutes=55))
    step(engine, prefect, NOW + timedelta(minutes=55))
    assert (event(engine, event_id)["state"], prefect.calls[-1].attempt) == ("submitted", 2)
    prefect.states["run-2"] = "RUNNING"
    # 70 minutes after the claim, 15 after the attempt: not expired, still blocking.
    step(engine, prefect, NOW + timedelta(minutes=70))
    assert event(engine, event_id)["state"] == "submitted"
    assert claim(engine, W + timedelta(minutes=70), NOW + timedelta(minutes=70)) is None
    step(engine, prefect, NOW + timedelta(minutes=115))
    row = event(engine, event_id)
    assert row["state"] == "failed"
    assert row["reasons"] == ["drift_above_threshold", "claim_expired"]


# --- finding N2: one event's reconciliation error never blocks the others -----------------


def second_event(engine, state="submitted", flow_run_id="run-b", at=NOW):
    """A second active event, inserted directly (the cooldown would refuse to claim it)."""
    with engine.begin() as conn:
        inserted = conn.execute(
            tables.retraining_events.insert().values(
                window_end=W + timedelta(minutes=5),
                state=state,
                claimed_at=at,
                attempt_started_at=at,
                submitted_at=at if state != "claimed" else None,
                flow_run_id=flow_run_id,
                reasons=["drift_above_threshold"],
            )
        )
    return int(inserted.inserted_primary_key[0])


def test_permanent_reconciliation_error_fails_that_event_once(engine):
    from jerisk.monitoring.flow import RegistryOutcome

    prefect = FakePrefect()
    poison = submitted_event(engine, prefect)
    other = second_event(engine, state="training")
    prefect.states.update({"run-1": "FAILED", "run-b": "FAILED"})
    lookups = []

    def find(eid, claimed_at):
        lookups.append(eid)
        if eid == poison:
            raise ValueError("permanent registry search error")
        return RegistryOutcome("r-b", "5", False)

    with pytest.raises(ValueError, match="permanent registry search error"):
        step(engine, prefect, NOW + timedelta(minutes=5), find_version=find)
    assert step(engine, prefect, NOW + timedelta(minutes=10), find_version=find) is None
    assert lookups == [poison, other]
    row = event(engine, poison)
    assert row["state"] == "failed"
    assert row["reasons"] == ["drift_above_threshold", "reconciliation_failed"]
    assert event(engine, other)["state"] == "trained"


def test_transient_reconciliation_error_leaves_that_event_for_the_next_run(engine):
    prefect = FakePrefect()
    flaky = submitted_event(engine, prefect)
    other = second_event(engine, state="training")
    prefect.states.update({"run-1": "FAILED", "run-b": "CRASHED"})
    calls = []

    def find(eid, claimed_at):
        calls.append(eid)
        if eid == flaky and len(calls) == 1:
            raise httpx.ConnectError("mlflow down")

    assert step(engine, prefect, NOW + timedelta(minutes=5), find_version=find) is None
    assert event(engine, flaky)["state"] == "submitted"
    assert event(engine, other)["state"] == "submitted"  # resubmitted: no MLflow run recorded
    step(engine, prefect, NOW + timedelta(minutes=6), find_version=find)
    assert event(engine, flaky)["attempt"] == 2


def test_permanent_submission_reconciliation_error_fails_that_event_once(engine, monkeypatch):
    from jerisk.monitoring import flow as flow_module

    poison = claim(engine, W, NOW)
    other = second_event(engine, state="claimed", flow_run_id=None)
    real = flow_module.mark_submitted

    def broken_for_poison(conn, event_id, *args, **kwargs):
        if event_id == poison:
            raise ValueError("permanent write error")
        return real(conn, event_id, *args, **kwargs)

    monkeypatch.setattr(flow_module, "mark_submitted", broken_for_poison)
    prefect = FakePrefect()
    with pytest.raises(ValueError, match="permanent write error"):
        step(engine, prefect, NOW + timedelta(minutes=1))
    assert step(engine, prefect, NOW + timedelta(minutes=2)) is None
    row = event(engine, poison)
    assert row["state"] == "failed"
    assert row["reasons"] == ["drift_above_threshold", "reconciliation_failed"]
    assert event(engine, other)["state"] == "submitted"


# --- finding 6: decision errors -----------------------------------------------------------


def test_permanent_decision_error_is_recorded_once_and_the_window_skipped(engine, monkeypatch):
    drifted(engine)
    real, judged = rules.judge_window, []

    def broken_for_w(conn, latest, now):
        judged.append(to_utc(latest.window_end))
        if to_utc(latest.window_end) == W:
            raise RuntimeError("rule bug on this window")
        return real(conn, latest, now)

    monkeypatch.setattr(rules, "judge_window", broken_for_w)
    prefect = FakePrefect()
    with pytest.raises(RuntimeError, match="rule bug on this window"):
        step(engine, prefect, NOW)
    # Alert parity: the next run never falls back to an older window; no exception.
    assert step(engine, prefect, NOW + timedelta(minutes=1)) is None
    with engine.connect() as conn:
        decision, claimed = decide_and_claim(conn, clock=lambda: NOW + timedelta(minutes=1))
    assert (decision.trigger, decision.window_end, claimed) == (False, W, None)
    assert decision.reasons == ["window_decision_failed"]
    assert decide(engine, NOW + timedelta(minutes=1)).reasons == ["window_decision_failed"]
    assert judged == [W]
    (error,) = decision_errors(engine)
    assert (to_utc(error["window_end"]), error["code"]) == (W, "decision_failed")
    assert error["details"] == {"error_type": "RuntimeError"}
    assert events(engine) == []
    # Only a newer measured window can trigger.
    seed_window(engine, W + timedelta(minutes=5), drift=0.5)
    later = NOW + timedelta(minutes=5)
    event_id = step(engine, prefect, later)
    assert event_id is not None
    assert to_utc(event(engine, event_id)["window_end"]) == W + timedelta(minutes=5)


def test_permanent_error_before_any_window_is_deduplicated_per_hour(engine, monkeypatch):
    def broken(conn, now):
        raise RuntimeError("query bug")

    monkeypatch.setattr(rules, "latest_measured_window", broken)
    prefect = FakePrefect()
    for minutes in (0, 30, 61):
        with pytest.raises(RuntimeError, match="query bug"):
            step(engine, prefect, NOW + timedelta(minutes=minutes))
    errors = decision_errors(engine)
    assert [(e["window_end"], e["code"]) for e in errors] == [(None, "decision_failed")] * 2
    assert [to_utc(e["occurred_at"]) for e in errors] == [NOW, NOW + timedelta(minutes=61)]


def test_transient_decision_error_records_nothing(engine, monkeypatch):
    drifted(engine)

    def unreachable(conn, latest, now):
        raise TRANSIENT_DB

    monkeypatch.setattr(rules, "judge_window", unreachable)
    assert step(engine, FakePrefect(), NOW) is None
    assert (decision_errors(engine), events(engine)) == ([], [])


def test_transient_rule_error_is_left_for_the_next_run(engine, stream, run_once, monkeypatch):
    fill_window(engine, stream[:40], W)

    def unreachable(conn, now):
        raise TRANSIENT_DB

    monkeypatch.setattr(rules, "latest_measured_window", unreachable)
    at = W + timedelta(minutes=6)
    result = run_once(engine, at, **hooks(FakePrefect(), at))
    assert result.data_passes == [W + timedelta(minutes=5)]
    assert result.retraining_event is None
    assert decision_errors(engine) == []


def test_unexpected_rule_error_fails_the_run_after_the_passes(
    engine, stream, run_once, monkeypatch
):
    fill_window(engine, stream[:40], W)

    def broken(conn, now):
        raise RuntimeError("rule bug")

    monkeypatch.setattr(rules, "latest_measured_window", broken)
    at = W + timedelta(minutes=6)
    with pytest.raises(RuntimeError, match="rule bug"):
        run_once(engine, at, **hooks(FakePrefect(), at))
    passes = [p for p in rows(engine, tables.monitoring_passes) if p["kind"] == "data"]
    assert len(passes) == 1


# --- the training run records its outcome on the event ----------------------------------

WORKER_AT = NOW + timedelta(minutes=1)  # the worker's clock in the training tests


@pytest.fixture
def training_env(engine, tmp_path, monkeypatch, prefect_harness):
    """Fresh MLflow store and the SQLite database the training run reads its event from."""
    from jerisk.training import flow as training_module

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.setenv("JERISK_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setenv("JERISK_DATABASE_URL", engine.url.render_as_string(hide_password=False))
    monkeypatch.setattr(training_module, "RETRAINING_CLOCK", lambda: WORKER_AT)
    monkeypatch.setattr(training_module, "READ_BACKOFF_SEC", 0.0)
    monkeypatch.chdir(tmp_path)
    return engine


def retrain(engine, event_id, **overrides):
    """``training_flow`` with the event's own parameters, as the deployment passes them."""
    row = event(engine, event_id)
    params = {
        "retraining_event_id": event_id,
        "claimed_at": to_utc(row["claimed_at"]).isoformat(),
        "attempt": row["attempt"],
        **overrides,
    }
    return training_flow(FIXTURE, n_trials=N_TRIALS, **params)


def registered_versions():
    from jerisk.registry import REGISTERED_MODEL

    return mlflow.MlflowClient().search_model_versions(f"name='{REGISTERED_MODEL}'")


def fake_lines(conn, cutoff):
    return pd.DataFrame({"posting_id": ["x"]})


def test_training_flow_records_outcome(training_env, stream):
    from jerisk.registry import REGISTERED_MODEL

    engine = training_env
    released, unreleased, _ = audited_population(engine, stream, NOW)
    event_id = claim(engine, W, NOW)
    outcome = retrain(engine, event_id)
    row = event(engine, event_id)
    assert row["state"] == "trained" and row["finished_at"] is not None
    assert (row["run_id"], row["new_version"], row["promoted"]) == (
        outcome.run_id,
        outcome.version,
        outcome.promoted,
    )
    assert row["reasons"] == ["drift_above_threshold"]
    assert row["flow_run_id"] and to_utc(row["started_at"]) == WORKER_AT
    client = mlflow.MlflowClient()
    tags = client.get_run(outcome.run_id).data.tags
    assert tags["extra_audited_entries"] == str(len(released))
    expected = {
        "retraining_event_id": str(event_id),
        "retraining_claimed_at": "20261204T100200000000Z",
    }
    assert expected.items() <= tags.items()
    version_tags = client.get_model_version(REGISTERED_MODEL, outcome.version).tags
    assert expected.items() <= version_tags.items()
    assert released <= outcome.training_ids
    assert not unreleased & outcome.training_ids


def test_end_to_end_once(training_env, stream, run_once):
    """Plan test 5, one chained run: monitoring -> rule -> claim -> training -> registry.

    Test-only shortcut: ``submit_training`` runs ``training_flow`` in-process; production
    submits the ``training`` deployment instead (``submit_training_deployment``).
    """
    from jerisk.registry import PRODUCTION_ALIAS, REGISTERED_MODEL

    engine = training_env
    drifted(engine)  # previous window, drifted window, threshold: the rule triggers
    released, unreleased, _ = audited_population(engine, stream, NOW)
    client = mlflow.MlflowClient()
    versions_before = len(registered_versions())
    prefect = FakePrefect()
    submitted, outcomes = [], []

    def train_in_process(claimed: ClaimedEvent) -> str:
        submitted.append(claimed)
        outcomes.append(retrain(engine, claimed.id))
        return "in-process"

    later = NOW + timedelta(minutes=1)
    first = run_once(engine, NOW, **{**hooks(prefect, NOW), "submit_training": train_in_process})
    second = run_once(
        engine, later, **{**hooks(prefect, later), "submit_training": train_in_process}
    )

    (row,) = events(engine)
    assert row["state"] == "trained"
    assert [c.id for c in submitted] == [row["id"]]
    assert (first.retraining_event, second.retraining_event) == (row["id"], None)
    (outcome,) = outcomes
    versions = registered_versions()
    assert len(versions) == versions_before + 1
    assert (row["run_id"], row["new_version"]) == (outcome.run_id, outcome.version)
    # promoted is the gate's decision, as the registry recorded it.
    version = client.get_model_version(REGISTERED_MODEL, outcome.version)
    assert row["promoted"] == outcome.promoted
    assert version.tags["promoted"] == str(row["promoted"]).lower()
    production = client.get_registered_model(REGISTERED_MODEL).aliases.get(PRODUCTION_ALIAS)
    assert (str(production) == outcome.version) == row["promoted"]
    assert released <= outcome.training_ids
    assert not unreleased & outcome.training_ids
    # An auditor can prove from MLflow alone which entries entered the retraining.
    recorded = client.download_artifacts(row["run_id"], "training_ids.json")
    with open(recorded, encoding="utf-8") as handle:
        artifact = json.load(handle)
    assert artifact["training_ids"] == sorted(outcome.training_ids)
    assert released <= set(artifact["training_ids"])
    assert not unreleased & set(artifact["training_ids"])
    assert artifact["extra_audited_ids"] == sorted(released)


def test_training_failure_marks_event_failed(training_env, stream):
    engine = training_env
    posting_id = score(engine, stream[0], NOW - timedelta(minutes=10))
    release(engine, posting_id, released_at=NOW - timedelta(minutes=1), label=1, marking=0)
    event_id = claim(engine, W, NOW)
    with pytest.raises(DataValidationError):
        retrain(engine, event_id)
    row = event(engine, event_id)
    assert row["state"] == "failed" and row["finished_at"] is not None
    assert row["reasons"] == ["drift_above_threshold", "training_failed"]
    assert mlflow.get_experiment_by_name("je-risk-sampling") is None  # nothing was trained


def test_no_released_labels_fails_with_its_own_code(training_env, stream):
    engine = training_env
    posting_id = score(engine, stream[0], NOW - timedelta(minutes=10))
    release(engine, posting_id, released_at=NOW + timedelta(minutes=1))  # after the claim
    event_id = claim(engine, W, NOW)
    with pytest.raises(NoReleasedLabels) as raised:
        retrain(engine, event_id)
    assert raised.value.code == "no_released_labels"
    row = event(engine, event_id)
    assert row["state"] == "failed"
    assert row["reasons"] == ["drift_above_threshold", "no_released_labels"]
    assert mlflow.get_experiment_by_name("je-risk-sampling") is None


@pytest.mark.parametrize(
    ("released", "error", "code"),
    [
        (False, NoReleasedLabels, "no_released_labels"),
        (True, DataValidationError, "training_failed"),
    ],
)
def test_failed_mark_keeps_the_training_error(
    training_env, stream, monkeypatch, released, error, code
):
    from jerisk.training import flow as training_module

    engine = training_env
    posting_id = score(engine, stream[0], NOW - timedelta(minutes=10))
    if released:
        release(engine, posting_id, released_at=NOW - timedelta(minutes=1), label=1, marking=0)
    event_id = claim(engine, W, NOW)

    def broken_mark(*args, **kwargs):
        raise RuntimeError("database refused the update")

    monkeypatch.setattr(training_module, "mark_failed", broken_mark)
    with pytest.raises(error):
        retrain(engine, event_id)
    assert event(engine, event_id)["state"] == "training"
    from jerisk.monitoring.flow import read_flow_run_state, reconcile_training

    row = event(engine, event_id)
    assert read_flow_run_state(row["flow_run_id"]) == code
    reconcile_training(
        engine,
        clock=lambda: NOW + timedelta(minutes=3),
        read_state=read_flow_run_state,
        find_version=no_version,
        errors=[],
    )
    row = event(engine, event_id)
    assert (row["state"], row["attempt"], row["reasons"][-1]) == ("failed", 1, code)


def test_outcome_on_an_event_no_longer_training_raises(training_env, stream, monkeypatch):
    from jerisk.monitoring.rules import RetrainingEventNotClaimed
    from jerisk.training import flow as training_module

    engine = training_env
    audited_population(engine, stream, NOW)
    event_id = claim(engine, W, NOW)
    monkeypatch.setattr(training_module, "mark_trained", lambda *args, **kwargs: False)
    with pytest.raises(RetrainingEventNotClaimed) as raised:
        retrain(engine, event_id)
    assert raised.value.code == "retraining_event_not_claimed"


def test_outcome_already_recorded_by_a_lost_commit_is_accepted(training_env, stream, monkeypatch):
    """The first write committed but its reply was lost (a transient error): the retry finds
    the event already trained by this run and accepts it."""
    from jerisk.training import flow as training_module

    engine = training_env
    audited_population(engine, stream, NOW)
    event_id = claim(engine, W, NOW)
    calls = []

    def committed_then_lost(conn, *args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            with engine.begin() as other:  # commits outside the retried transaction
                assert rules.mark_trained(other, *args, **kwargs)
            raise TRANSIENT_DB
        return rules.mark_trained(conn, *args, **kwargs)

    monkeypatch.setattr(training_module, "mark_trained", committed_then_lost)
    outcome = retrain(engine, event_id)
    assert len(calls) == 2  # the retry ran, and found the event already trained
    row = event(engine, event_id)
    assert (row["state"], row["run_id"]) == ("trained", outcome.run_id)


def test_invalid_event_does_not_train(training_env):
    engine = training_env
    with pytest.raises(RetrainingEventRefused) as unknown:
        training_flow(
            FIXTURE,
            n_trials=N_TRIALS,
            retraining_event_id=999,
            claimed_at=NOW.isoformat(),
            attempt=1,
        )
    assert unknown.value.code == "retraining_event_invalid"
    event_id = claim(engine, W, NOW)
    with engine.begin() as conn:
        mark_failed(conn, event_id, "submit_failed", clock=lambda: NOW)
    with pytest.raises(RetrainingEventRefused) as not_claimed:
        retrain(engine, event_id)
    assert not_claimed.value.code == "retraining_event_invalid"
    assert event(engine, event_id)["reasons"] == ["drift_above_threshold", "submit_failed"]
    assert mlflow.get_experiment_by_name("je-risk-sampling") is None


# --- finding 3: ownership, expiry and generation ------------------------------------------


def test_old_queued_run_after_its_replacement_refuses(training_env, monkeypatch):
    """Event 1 expired while queued; event 2 replaced it. Event 1's run starts last and
    refuses, so nothing is fitted for it."""
    from jerisk.training import flow as training_module

    engine = training_env
    first = claim(engine, W, NOW)
    with engine.begin() as conn:
        assert mark_submitted(conn, first, 1, "run-old", clock=lambda: NOW)
    later = NOW + CLAIM_EXPIRY + timedelta(minutes=1)
    second = claim(engine, W + timedelta(minutes=65), later)
    assert second is not None
    monkeypatch.setattr(training_module, "RETRAINING_CLOCK", lambda: later + timedelta(minutes=1))
    with pytest.raises(RetrainingEventRefused) as raised:
        retrain(engine, first)
    assert raised.value.code == "claim_expired"
    row = event(engine, first)
    assert row["state"] == "failed"
    assert row["reasons"] == ["drift_above_threshold", "claim_expired"]
    assert mlflow.get_experiment_by_name("je-risk-sampling") is None
    assert event(engine, second)["state"] == "claimed"


def test_two_claims_an_hour_apart_with_sequential_workers_fit_once(training_env, monkeypatch):
    from jerisk.training import flow as training_module
    from jerisk.training.flow import TrainingOutcome

    engine = training_env
    first = claim(engine, W, NOW)
    second = claim(engine, W + timedelta(minutes=60), NOW + CLAIM_EXPIRY)
    assert second is not None
    fits = []

    def fake_train(data_path, extra, n_trials, *, guard=None, version_tags=None):
        fits.append(version_tags)
        guard("run-fit")
        guard("run-fit")
        return TrainingOutcome("2", "run-fit", False, "", frozenset())

    monkeypatch.setattr(training_module, "_train", fake_train)
    monkeypatch.setattr(training_module, "released_training_lines", fake_lines)
    worker_at = NOW + CLAIM_EXPIRY + timedelta(seconds=1)
    monkeypatch.setattr(training_module, "RETRAINING_CLOCK", lambda: worker_at)
    with pytest.raises(RetrainingEventRefused) as raised:
        retrain(engine, first)
    assert raised.value.code == "claim_expired"
    retrain(engine, second)
    assert len(fits) == 1 and fits[0]["retraining_event_id"] == str(second)
    assert [e["state"] for e in events(engine)] == ["failed", "trained"]


def test_reset_database_same_id_other_claimed_at_refuses(training_env):
    """A queued run from before a database reset names the same id with another claim."""
    engine = training_env
    event_id = claim(engine, W, NOW)
    with pytest.raises(RetrainingEventRefused) as raised:
        retrain(engine, event_id, claimed_at=(NOW - timedelta(days=1)).isoformat())
    assert raised.value.code == "retraining_event_superseded"
    with pytest.raises(RetrainingEventRefused) as other_attempt:
        retrain(engine, event_id, attempt=2)
    assert other_attempt.value.code == "retraining_event_superseded"
    assert event(engine, event_id)["state"] == "claimed"
    assert mlflow.get_experiment_by_name("je-risk-sampling") is None


def test_ownership_lost_before_registration_registers_nothing(training_env, monkeypatch):
    from jerisk.training import flow as training_module
    from jerisk.training.flow import TrainingOutcome

    engine = training_env
    event_id = claim(engine, W, NOW)
    registered = []

    def fake_train(data_path, extra, n_trials, *, guard=None, version_tags=None):
        guard("run-fit")
        # A reconciliation marks the event lost while the final model is being fitted.
        with engine.begin() as conn:
            conn.execute(tables.retraining_events.update().values(state="failed"))
        guard("run-fit")
        registered.append(True)
        return TrainingOutcome("2", "run-fit", False, "", frozenset())

    monkeypatch.setattr(training_module, "_train", fake_train)
    monkeypatch.setattr(training_module, "released_training_lines", fake_lines)
    with pytest.raises(RetrainingEventRefused) as raised:
        retrain(engine, event_id)
    assert raised.value.code == "retraining_event_superseded"
    assert registered == []
    assert event(engine, event_id)["run_id"] == "run-fit"


# --- finding 4: a transient read of released labels -------------------------------------


def test_transient_read_then_success_trains_once_with_the_original_cutoff(
    training_env, stream, monkeypatch
):
    from jerisk.training import flow as training_module

    engine = training_env
    released, _, _ = audited_population(engine, stream, NOW)
    event_id = claim(engine, W, NOW)
    cutoffs = []

    def timeout_then_read(conn, cutoff):
        cutoffs.append(to_utc(cutoff))
        if len(cutoffs) == 1:
            raise sa.exc.OperationalError("SELECT", {}, TimeoutError("read timed out"))
        return released_training_lines(conn, cutoff)

    monkeypatch.setattr(training_module, "released_training_lines", timeout_then_read)
    before = len(registered_versions())
    outcome = retrain(engine, event_id)
    assert cutoffs == [NOW, NOW]
    assert len(registered_versions()) == before + 1
    row = event(engine, event_id)
    assert (row["state"], row["new_version"]) == ("trained", outcome.version)
    assert released <= outcome.training_ids


def test_transient_read_exhausted_returns_the_event_to_submitted(training_env, monkeypatch):
    from jerisk.training import flow as training_module

    engine = training_env
    event_id = claim(engine, W, NOW)
    calls = []

    def always_timeout(conn, cutoff):
        calls.append(cutoff)
        raise TRANSIENT_DB

    monkeypatch.setattr(training_module, "released_training_lines", always_timeout)
    with pytest.raises(sa.exc.OperationalError):
        retrain(engine, event_id)
    assert len(calls) == training_module.READ_ATTEMPTS == 3
    row = event(engine, event_id)
    assert (row["state"], row["started_at"], row["attempt"]) == ("submitted", None, 1)
    assert to_utc(row["claimed_at"]) == NOW


def test_permanent_read_error_fails_the_event(training_env, monkeypatch):
    from jerisk.training import flow as training_module

    engine = training_env
    event_id = claim(engine, W, NOW)

    def broken(conn, cutoff):
        raise ValueError("corrupt stored entry")

    monkeypatch.setattr(training_module, "released_training_lines", broken)
    with pytest.raises(ValueError, match="corrupt stored entry"):
        retrain(engine, event_id)
    row = event(engine, event_id)
    assert row["reasons"] == ["drift_above_threshold", "training_failed"]


# --- finding 5: no double registration ---------------------------------------------------


def outage_after_registration(engine, stream, monkeypatch):
    """Train an event whose two outcome writes both fail; its id and the versions before."""
    from jerisk.training import flow as training_module

    audited_population(engine, stream, NOW)
    event_id = claim(engine, W, NOW)

    def unreachable(*args, **kwargs):
        raise TRANSIENT_DB

    monkeypatch.setattr(training_module, "mark_trained", unreachable)
    before = len(registered_versions())
    with pytest.raises(sa.exc.OperationalError):
        retrain(engine, event_id)
    monkeypatch.setattr(training_module, "mark_trained", rules.mark_trained)
    row = event(engine, event_id)
    assert row["state"] == "training" and row["run_id"]
    assert len(registered_versions()) == before + 1
    return event_id, before


def test_outage_after_registration_is_recorded_from_the_registry(training_env, stream, monkeypatch):
    from jerisk.monitoring.flow import find_event_version

    engine = training_env
    event_id, before = outage_after_registration(engine, stream, monkeypatch)
    prefect = FakePrefect()
    prefect.states[event(engine, event_id)["flow_run_id"]] = "FAILED"
    step(engine, prefect, NOW + timedelta(minutes=20), find_version=find_event_version)
    row = event(engine, event_id)
    assert row["state"] == "trained"
    (version,) = [v for v in registered_versions() if v.version == int(row["new_version"])]
    assert row["run_id"] == version.run_id
    assert row["promoted"] == (version.tags["promoted"] == "true")
    assert len(registered_versions()) == before + 1  # one registered version in total
    assert prefect.calls == []


def test_rerun_after_a_lost_final_write_does_not_fit_again(training_env, stream, monkeypatch):
    engine = training_env
    event_id, before = outage_after_registration(engine, stream, monkeypatch)
    runs_before = len(mlflow.search_runs(search_all_experiments=True))
    with pytest.raises(RetrainingEventRefused) as raised:
        retrain(engine, event_id)  # the same flow run's parameters, run again
    assert raised.value.code == "retraining_event_already_started"
    assert len(mlflow.search_runs(search_all_experiments=True)) == runs_before
    assert len(registered_versions()) == before + 1
    assert event(engine, event_id)["state"] == "training"


# --- finding N1: a registration never ends on a failed event ------------------------------


def test_failure_after_registration_is_recorded_trained_from_the_registry(
    training_env, monkeypatch
):
    from jerisk.monitoring.flow import RegistryOutcome
    from jerisk.training import flow as training_module

    engine = training_env
    event_id = claim(engine, W, NOW)

    def registered_then_broken(data_path, extra, n_trials, *, guard=None, version_tags=None):
        guard("run-x")
        guard("run-x", final=True)
        # The version is registered with its tags here, then the promoted tag write fails.
        raise RuntimeError("set_model_version_tag failed")

    monkeypatch.setattr(training_module, "_train", registered_then_broken)
    monkeypatch.setattr(training_module, "released_training_lines", fake_lines)
    with pytest.raises(RuntimeError, match="set_model_version_tag failed"):
        retrain(engine, event_id)
    row = event(engine, event_id)
    assert (row["state"], row["run_id"], row["reasons"]) == (
        "training",
        "run-x",
        ["drift_above_threshold"],
    )
    prefect = FakePrefect()
    prefect.states[row["flow_run_id"]] = "FAILED"
    step(
        engine,
        prefect,
        NOW + timedelta(minutes=5),
        find_version=lambda e, c: RegistryOutcome("run-x", "7", True),
    )
    row = event(engine, event_id)
    assert (row["state"], row["new_version"], row["promoted"]) == ("trained", "7", True)


def test_failure_after_registration_without_a_version_is_training_lost(training_env, monkeypatch):
    from jerisk.training import flow as training_module

    engine = training_env
    event_id = claim(engine, W, NOW)

    def broken_at_registration(data_path, extra, n_trials, *, guard=None, version_tags=None):
        guard("run-x")
        guard("run-x", final=True)
        raise TRANSIENT_DB  # transient or not: past this point the registry decides

    monkeypatch.setattr(training_module, "_train", broken_at_registration)
    monkeypatch.setattr(training_module, "released_training_lines", fake_lines)
    with pytest.raises(sa.exc.OperationalError):
        retrain(engine, event_id)
    row = event(engine, event_id)
    assert row["state"] == "training"
    prefect = FakePrefect()
    prefect.states[row["flow_run_id"]] = "FAILED"
    step(engine, prefect, NOW + timedelta(minutes=5))
    row = event(engine, event_id)
    assert row["reasons"] == ["drift_above_threshold", "training_lost"]
    assert prefect.calls == []


def test_expiry_between_the_last_check_and_registration_ends_trained(training_env, monkeypatch):
    """Reconciliation records ``claim_expired`` after the worker's last ownership check; the
    worker registers anyway. A later run finds the tagged version: ``failed`` -> ``trained``."""
    from jerisk.monitoring.flow import RegistryOutcome
    from jerisk.monitoring.rules import RetrainingEventNotClaimed
    from jerisk.training import flow as training_module

    engine = training_env
    event_id = claim(engine, W, NOW)
    expired_at = NOW + CLAIM_EXPIRY + timedelta(minutes=1)
    registered = {}

    def expires_then_registers(data_path, extra, n_trials, *, guard=None, version_tags=None):
        guard("run-x")
        guard("run-x", final=True)
        step(engine, FakePrefect(), expired_at)  # no version yet: claim_expired
        registered["tags"] = version_tags
        return training_module.TrainingOutcome("7", "run-x", True, "", frozenset())

    monkeypatch.setattr(training_module, "_train", expires_then_registers)
    monkeypatch.setattr(training_module, "released_training_lines", fake_lines)
    with pytest.raises(RetrainingEventNotClaimed):
        retrain(engine, event_id)
    row = event(engine, event_id)
    assert (row["state"], row["run_id"]) == ("failed", "run-x")
    assert row["reasons"] == ["drift_above_threshold", "claim_expired"]

    def found(eid, claimed_at):
        assert (str(eid), rules.claim_stamp(claimed_at)) == (
            registered["tags"]["retraining_event_id"],
            registered["tags"]["retraining_claimed_at"],
        )
        return RegistryOutcome("run-x", "7", True)

    step(engine, FakePrefect(), expired_at + timedelta(minutes=5), find_version=found)
    row = event(engine, event_id)
    assert (row["state"], row["new_version"], row["promoted"]) == ("trained", "7", True)
    assert row["reasons"] == ["drift_above_threshold", "claim_expired"]


class DeniedPrefect(FakePrefect):
    """A Prefect API that refuses to read flow runs (a permanent 403)."""

    def state(self, flow_run_id: str) -> str | None:
        raise http_error(403)


def test_permanent_state_read_error_during_registration_ends_trained(training_env, monkeypatch):
    """R1: a live worker past its final check; one monitoring run whose Prefect state read
    fails permanently (403) runs meanwhile; the worker registers. The event is not failed by
    that run, so the worker records ``trained``."""
    from jerisk.training import flow as training_module

    engine = training_env
    event_id = claim(engine, W, NOW)
    seen = {}

    def denied_read_then_registers(data_path, extra, n_trials, *, guard=None, version_tags=None):
        guard("run-x")
        guard("run-x", final=True)
        with pytest.raises(httpx.HTTPStatusError):
            step(engine, DeniedPrefect(), NOW + timedelta(minutes=5))
        seen["during"] = dict(event(engine, event_id))
        return training_module.TrainingOutcome("7", "run-x", True, "", frozenset())

    monkeypatch.setattr(training_module, "_train", denied_read_then_registers)
    monkeypatch.setattr(training_module, "released_training_lines", fake_lines)
    retrain(engine, event_id)
    assert (seen["during"]["state"], seen["during"]["reasons"]) == (
        "training",
        ["drift_above_threshold"],
    )
    row = event(engine, event_id)
    assert (row["state"], row["new_version"], row["promoted"]) == ("trained", "7", True)
    assert row["reasons"] == ["drift_above_threshold"]


def test_crashed_worker_past_its_final_check_that_registers_ends_trained(training_env, monkeypatch):
    """R1: Prefect marks a still-running worker CRASHED after its final check; reconciliation
    records ``training_lost``, then the worker registers. The late lookup finds the version:
    ``failed`` -> ``trained``."""
    from jerisk.monitoring.flow import RegistryOutcome
    from jerisk.monitoring.rules import RetrainingEventNotClaimed
    from jerisk.training import flow as training_module

    engine = training_env
    event_id = claim(engine, W, NOW)

    def crashed_then_registers(data_path, extra, n_trials, *, guard=None, version_tags=None):
        guard("run-x")
        guard("run-x", final=True)
        prefect = FakePrefect()
        prefect.states[event(engine, event_id)["flow_run_id"]] = "CRASHED"
        step(engine, prefect, NOW + timedelta(minutes=5))  # no version yet: training_lost
        return training_module.TrainingOutcome("7", "run-x", True, "", frozenset())

    monkeypatch.setattr(training_module, "_train", crashed_then_registers)
    monkeypatch.setattr(training_module, "released_training_lines", fake_lines)
    with pytest.raises(RetrainingEventNotClaimed):
        retrain(engine, event_id)
    row = event(engine, event_id)
    assert (row["state"], row["reasons"]) == ("failed", ["drift_above_threshold", "training_lost"])
    lookups = []

    def found(eid, claimed_at):
        lookups.append(eid)
        return RegistryOutcome("run-x", "7", True)

    step(engine, FakePrefect(), NOW + timedelta(minutes=10), find_version=found)
    assert lookups == [event_id]
    row = event(engine, event_id)
    assert (row["state"], row["new_version"], row["promoted"]) == ("trained", "7", True)
    assert row["reasons"] == ["drift_above_threshold", "training_lost"]


def failed_with_run(engine, window_end, code, *, run_id="run-x"):
    """A ``failed`` event whose last reason is ``code``, with ``run_id`` set; its id."""
    with engine.begin() as conn:
        inserted = conn.execute(
            tables.retraining_events.insert().values(
                window_end=window_end,
                state="claimed",
                claimed_at=NOW,
                attempt_started_at=NOW,
                run_id=run_id,
                reasons=["drift_above_threshold"],
            )
        )
        event_id = int(inserted.inserted_primary_key[0])
        assert mark_failed(conn, event_id, code, clock=lambda: NOW)
    return event_id


def test_late_lookup_reasons_are_a_literal_set():
    assert rules.LATE_LOOKUP_REASONS == ("claim_expired", "training_lost", "reconciliation_failed")


def test_expired_lookup_is_bounded_and_needs_an_mlflow_run(engine):
    """Only ``failed`` events whose last reason is in ``LATE_LOOKUP_REASONS``, with an MLflow
    run, claimed within ``EXPIRED_LOOKUP_PERIOD``, are looked up again."""
    from jerisk.monitoring.flow import RegistryOutcome

    expired = failed_with_run(engine, W, "claim_expired")
    lost = failed_with_run(engine, W + timedelta(minutes=5), "training_lost")
    broken = failed_with_run(engine, W + timedelta(minutes=10), "reconciliation_failed")
    exhausted = failed_with_run(engine, W + timedelta(minutes=15), "retries_exhausted")
    closed = failed_with_run(engine, W + timedelta(minutes=20), "registry_lookup_failed")
    no_run = failed_with_run(engine, W + timedelta(minutes=25), "claim_expired", run_id=None)
    lookups = []

    def find(eid, claimed_at):
        lookups.append(eid)

    late = NOW + rules.EXPIRED_LOOKUP_PERIOD
    step(engine, FakePrefect(), late - timedelta(seconds=1), find_version=find)
    assert lookups == [expired, lost, broken]
    step(engine, FakePrefect(), late, find_version=find)
    assert lookups == [expired, lost, broken]

    def found(eid, claimed_at):
        return RegistryOutcome("run-x", "7", False)

    step(engine, FakePrefect(), late, find_version=found)  # beyond the bound: never settled
    assert event(engine, expired)["state"] == "failed"
    outcome = {"run_id": "run-x", "new_version": "7", "promoted": False}
    with engine.begin() as conn:  # a last reason outside the set is never moved to trained
        for event_id in (exhausted, closed):
            assert not rules.record_registry_outcome(
                conn,
                event_id,
                state="failed",
                attempt=1,
                last_reasons=rules.LATE_LOOKUP_REASONS,
                **outcome,
            )
        assert rules.record_registry_outcome(
            conn,
            lost,
            state="failed",
            attempt=1,
            last_reasons=rules.LATE_LOOKUP_REASONS,
            clock=lambda: late,
            **outcome,
        )
    assert {event(engine, i)["state"] for i in (exhausted, closed, no_run)} == {"failed"}
    assert event(engine, lost)["state"] == "trained"


@pytest.mark.parametrize("last_reason", ["claim_expired", "training_lost", "reconciliation_failed"])
def test_permanent_error_in_the_late_lookup_closes_it(engine, last_reason):
    """R1: a permanent error in the late lookup closes the event with the literal
    ``registry_lookup_failed``, outside the looked-up set: one exception, no second lookup."""
    event_id = failed_with_run(engine, W, last_reason)
    finished_at = event(engine, event_id)["finished_at"]
    lookups = []

    def broken(eid, claimed_at):
        lookups.append(eid)
        raise ValueError("permanent registry search error")

    with pytest.raises(ValueError):
        step(engine, FakePrefect(), NOW + timedelta(minutes=5), find_version=broken)
    assert step(engine, FakePrefect(), NOW + timedelta(minutes=10), find_version=broken) is None
    assert lookups == [event_id]
    row = event(engine, event_id)
    assert row["reasons"] == ["drift_above_threshold", last_reason, "registry_lookup_failed"]
    assert row["finished_at"] == finished_at  # the cooldown is not restarted


def test_transient_error_during_the_matrix_resubmits(training_env, monkeypatch):
    from jerisk.training import flow as training_module

    engine = training_env
    event_id = claim(engine, W, NOW)

    def matrix_outage(data_path, extra, n_trials, *, guard=None, version_tags=None):
        guard("run-x")
        raise TRANSIENT_DB

    monkeypatch.setattr(training_module, "_train", matrix_outage)
    monkeypatch.setattr(training_module, "released_training_lines", fake_lines)
    with pytest.raises(sa.exc.OperationalError):
        retrain(engine, event_id)
    row = event(engine, event_id)
    assert (row["state"], row["run_id"], row["attempt"]) == ("submitted", None, 1)
    prefect = FakePrefect()
    prefect.states[row["flow_run_id"]] = "FAILED"
    step(engine, prefect, NOW + timedelta(minutes=5))
    row = event(engine, event_id)
    assert (row["state"], row["attempt"], to_utc(row["claimed_at"])) == ("submitted", 2, NOW)
    assert [c.attempt for c in prefect.calls] == [2]


def test_transient_error_in_the_final_fit_with_its_release_lost_resubmits(
    training_env, monkeypatch
):
    """Finding M3: a transient error after the first check (``run_id`` recorded) but before
    the final one, with the release lost, registered nothing (``registering_at`` empty): the
    next monitoring run resubmits the event instead of recording ``training_lost``."""
    from jerisk.training import flow as training_module

    engine = training_env
    event_id = claim(engine, W, NOW)

    def final_fit_outage(data_path, extra, n_trials, *, guard=None, version_tags=None):
        guard("run-x")
        raise TRANSIENT_DB

    def down(*args, **kwargs):
        raise TRANSIENT_DB

    monkeypatch.setattr(training_module, "_train", final_fit_outage)
    monkeypatch.setattr(training_module, "released_training_lines", fake_lines)
    monkeypatch.setattr(training_module, "release_ownership", down)
    with pytest.raises(sa.exc.OperationalError):
        retrain(engine, event_id)
    row = event(engine, event_id)
    assert (row["state"], row["run_id"], row["registering_at"]) == ("training", "run-x", None)
    prefect = FakePrefect()
    prefect.states[row["flow_run_id"]] = "FAILED"
    step(engine, prefect, NOW + timedelta(minutes=5))
    row = event(engine, event_id)
    assert (row["state"], row["attempt"], row["run_id"]) == ("submitted", 2, None)
    assert row["reasons"] == ["drift_above_threshold"]
    assert to_utc(row["claimed_at"]) == NOW


def test_final_check_committed_with_a_lost_reply_then_released_resubmits(training_env, monkeypatch):
    """Finding N1 (wave 4 review): the final check commits (``registering_at`` stamped) but
    both tries report a transient error, so the worker never registers and releases the
    event. The release clears ``registering_at``: the next run resubmits, no ``training_lost``.
    """
    from jerisk.monitoring import flow as monitoring_module
    from jerisk.training import flow as training_module

    engine = training_env
    event_id = claim(engine, W, NOW)
    real = monitoring_module.write_retrying_once
    armed = {"on": False}

    def reply_lost(eng, write):
        if armed["on"]:
            armed["on"] = False
            real(eng, write)  # commits
            raise TRANSIENT_DB  # the reply is lost, and so is the retry's
        return real(eng, write)

    def final_check_reply_lost(data_path, extra, n_trials, *, guard=None, version_tags=None):
        guard("run-x")
        armed["on"] = True
        guard("run-x", final=True)
        raise AssertionError("not reached")

    monkeypatch.setattr(training_module, "_train", final_check_reply_lost)
    monkeypatch.setattr(training_module, "released_training_lines", fake_lines)
    monkeypatch.setattr(monitoring_module, "write_retrying_once", reply_lost)
    with pytest.raises(sa.exc.OperationalError):
        retrain(engine, event_id)
    monkeypatch.setattr(monitoring_module, "write_retrying_once", real)
    row = event(engine, event_id)
    assert (row["state"], row["run_id"], row["registering_at"]) == ("submitted", None, None)
    prefect = FakePrefect()
    prefect.states[row["flow_run_id"]] = "FAILED"
    step(engine, prefect, NOW + timedelta(minutes=5))
    row = event(engine, event_id)
    assert (row["state"], row["attempt"], row["reasons"]) == (
        "submitted",
        2,
        ["drift_above_threshold"],
    )


def test_final_check_records_registering_at(training_env, monkeypatch):
    """The final check before registration stamps ``registering_at`` (the worker's clock);
    the first check does not."""
    from jerisk.training import flow as training_module

    engine = training_env
    event_id = claim(engine, W, NOW)
    stamps = []

    def checks(data_path, extra, n_trials, *, guard=None, version_tags=None):
        guard("run-x")
        stamps.append(event(engine, event_id)["registering_at"])
        guard("run-x", final=True)
        stamps.append(to_utc(event(engine, event_id)["registering_at"]))
        return training_module.TrainingOutcome("7", "run-x", False, "", frozenset())

    monkeypatch.setattr(training_module, "_train", checks)
    monkeypatch.setattr(training_module, "released_training_lines", fake_lines)
    retrain(engine, event_id)
    assert stamps == [None, WORKER_AT]


def test_sustained_outage_resubmits_with_the_same_cutoff(training_env, monkeypatch):
    """Finding N3: the label read and the release both fail transiently; the event stays
    ``training`` with no MLflow run, and the next monitoring run resubmits attempt 2."""
    from jerisk.training import flow as training_module

    engine = training_env
    event_id = claim(engine, W, NOW)

    def down(*args, **kwargs):
        raise TRANSIENT_DB

    monkeypatch.setattr(training_module, "released_training_lines", down)
    monkeypatch.setattr(training_module, "release_ownership", down)
    with pytest.raises(sa.exc.OperationalError):
        retrain(engine, event_id)
    row = event(engine, event_id)
    assert (row["state"], row["run_id"]) == ("training", None)
    prefect = FakePrefect()
    prefect.states[row["flow_run_id"]] = "FAILED"
    step(engine, prefect, NOW + timedelta(minutes=5))
    row = event(engine, event_id)
    assert (row["state"], row["attempt"], to_utc(row["claimed_at"])) == ("submitted", 2, NOW)
    assert row["reasons"] == ["drift_above_threshold"]
    assert [(c.attempt, c.claimed_at) for c in prefect.calls] == [(2, NOW)]


# --- Postgres: concurrent claims and the claim clock ------------------------------------


@pytest.fixture
def pg():
    """The stack's Postgres, and a far-future base time unique to this test; every event,
    monitoring row and decision error this test writes in that period is deleted afterwards
    (a claim's cooldown is not bounded above)."""
    from test_api_integration import DATABASE_URL

    engine = sa.create_engine(DATABASE_URL)
    base = datetime(2190, 1, 1, tzinfo=UTC) + timedelta(minutes=(time.time_ns() // 1000) % 10**7)
    try:
        yield engine, base
    finally:
        low, high = base - timedelta(days=1), base + timedelta(days=1)
        with engine.begin() as conn:
            for table in (
                tables.retraining_events,
                tables.monitoring_passes,
                tables.monitoring_metrics,
                tables.retraining_decision_errors,
            ):
                conn.execute(table.delete().where(table.c.window_end.between(low, high)))
            for table in (
                tables.monitoring_thresholds,
                tables.monitoring_calibrations,
                tables.monitoring_references,
            ):
                conn.execute(table.delete().where(table.c.model_version.like("it-%")))
        engine.dispose()


def assert_clean(engine, at: datetime | None, end: datetime, until: datetime) -> None:
    """Finding N6: the shared database must not decide the test. At reference time ``at``
    (the database clock when None), no event may block a claim (``rules.blocking_events``),
    and no ``ok`` data pass may lie after the test's window ``end`` up to ``until``, the
    latest reference time the test decides at (a later window is never judged)."""
    p = tables.monitoring_passes
    with engine.connect() as conn:
        at = rules.reference_time(conn) if at is None else at
        blocking = rules.blocking_events(conn, at)
        later = conn.execute(
            sa.select(p.c.window_end, p.c.model_version).where(
                p.c.kind == "data",
                p.c.status == "ok",
                p.c.window_end > end,
                p.c.window_end <= until,
            )
        ).all()
    found = [(b.id, b.state, str(b.claimed_at), str(b.finished_at)) for b in blocking]
    assert not blocking, f"events blocking the claim at {at}: {found}"
    windows = [(str(w.window_end), w.model_version) for w in later]
    assert not later, f"measured windows after {end} up to {until}: {windows}"


def pg_version(engine) -> str:
    """A model version unique to this test, with the reference and calibration rows its
    threshold row needs on Postgres (foreign keys)."""
    version = f"it-{time.time_ns()}"
    with engine.begin() as conn:
        conn.execute(
            tables.monitoring_references.insert().values(
                model_version=version,
                numerical_columns=[],
                categorical_columns=[],
                indicator_columns=[],
            )
        )
        conn.execute(
            tables.monitoring_calibrations.insert().values(
                model_version=version,
                status="ok",
                q=0.99,
                n_windows=200,
                window_size=600,
                seed=0,
                n_population=600,
                details={},
            )
        )
    return version


@pytest.mark.integration
@pytest.mark.parametrize("same_window", [True, False], ids=["same_window", "two_windows"])
def test_concurrent_claims_one_winner(pg, same_window):
    """Two monitoring runs claiming at once, with different clocks: exactly one wins."""
    engine, base = pg
    ends = [base, base if same_window else base - timedelta(minutes=5)]
    clocks = [base + timedelta(seconds=10), base]
    assert_clean(engine, min(clocks), max(ends), max(clocks))
    barrier = threading.Barrier(2)

    def run(i):
        with engine.connect() as conn:
            barrier.wait(timeout=30)
            return claim_window(conn, ends[i], ["drift_above_threshold"], clock=lambda: clocks[i])

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, [0, 1], timeout=60))
    assert len([r for r in results if r is not None]) == 1


@pytest.mark.integration
def test_claim_waits_for_the_lock_and_sees_the_committed_claim(pg):
    """Deterministic: while another transaction holds the advisory lock the claim waits; once
    that transaction commits a newer claimed event, the claim returns None."""
    engine, base = pg
    assert_clean(engine, base, base, base)
    with engine.connect() as holder:
        holder.begin()
        holder.execute(sa.text("SELECT pg_advisory_xact_lock(:key)"), {"key": CLAIM_LOCK_KEY})
        with ThreadPoolExecutor(max_workers=1) as pool:

            def run():
                with engine.connect() as conn:
                    return claim_window(conn, base, ["drift_above_threshold"], clock=lambda: base)

            pending = pool.submit(run)
            time.sleep(0.5)
            assert not pending.done()  # blocked on the lock
            holder.execute(
                tables.retraining_events.insert().values(
                    window_end=base - timedelta(minutes=5),
                    state="claimed",
                    claimed_at=base + timedelta(seconds=10),
                    reasons=["drift_above_threshold"],
                )
            )
            holder.commit()
            assert pending.result(timeout=30) is None


def decide_during_held_lock(engine, clock, while_held):
    """Run ``decide_and_claim`` while another connection holds the claim lock; ``while_held``
    runs on the holder's connection before it commits. The decision and the claim."""
    with engine.connect() as holder:
        holder.begin()
        holder.execute(sa.text("SELECT pg_advisory_xact_lock(:key)"), {"key": CLAIM_LOCK_KEY})
        with ThreadPoolExecutor(max_workers=1) as pool:

            def run():
                with engine.connect() as conn:
                    return decide_and_claim(conn, clock=clock)

            pending = pool.submit(run)
            time.sleep(0.5)
            assert not pending.done()  # blocked on the lock
            while_held(holder)
            holder.commit()
            return pending.result(timeout=30)


@pytest.mark.integration
def test_pg_measurement_expires_during_the_lock_wait(pg):
    """The claim's clock is read after the lock: a window that expired during the wait is
    not claimed."""
    engine, base = pg
    assert_clean(engine, base + timedelta(minutes=2), base, base + ALERT_MAX_AGE)
    drifted(engine, end=base, version=pg_version(engine))
    reading = {"at": base + timedelta(minutes=2)}

    def time_passes(holder):
        reading["at"] = base + ALERT_MAX_AGE + timedelta(microseconds=1)

    decision, claimed = decide_during_held_lock(engine, lambda: reading["at"], time_passes)
    assert claimed is None
    assert (decision.trigger, decision.reasons) == (False, ["window_stale"])


@pytest.mark.integration
def test_pg_newer_normal_measurement_during_the_lock_wait(pg):
    engine, base = pg
    assert_clean(engine, base + timedelta(minutes=2), base, base + timedelta(minutes=6))
    version = pg_version(engine)
    drifted(engine, end=base, version=version)
    reading = {"at": base + timedelta(minutes=2)}

    def newer_window_measured(holder):
        seed_window_rows(holder, base + timedelta(minutes=5), drift=0.1, version=version)
        reading["at"] = base + timedelta(minutes=6)

    decision, claimed = decide_during_held_lock(
        engine, lambda: reading["at"], newer_window_measured
    )
    assert claimed is None
    assert decision.reasons == ["drift_not_above"]
    assert decision.window_end == base + timedelta(minutes=5)


@pytest.mark.integration
def test_pg_production_clock_is_read_after_the_lock_wait(pg):
    """Finding 8: no injected clock. A trained event finished ``COOLDOWN - 2 s`` ago blocks a
    claim dated at transaction start (``now()``) but not one dated 3 seconds later, after the
    lock wait (``clock_timestamp()``)."""
    engine, base = pg
    with engine.connect() as conn:
        db_now = conn.execute(sa.text("SELECT clock_timestamp()")).scalar_one()
    end = db_now - timedelta(seconds=1)  # a fresh window on the database clock
    assert_clean(engine, None, end, db_now + timedelta(minutes=1))
    drifted(engine, end=end, version=pg_version(engine))
    delta = timedelta(seconds=2)
    e = tables.retraining_events
    with engine.begin() as conn:
        conn.execute(
            e.insert().values(
                window_end=base,
                state="trained",
                claimed_at=sa.func.clock_timestamp() - timedelta(minutes=30),
                finished_at=sa.func.clock_timestamp() - COOLDOWN + delta,
                reasons=["drift_above_threshold"],
            )
        )
        finished_at = conn.execute(
            sa.select(e.c.finished_at).where(e.c.window_end == base)
        ).scalar_one()
    claimed = None
    try:

        def hold_past_the_boundary(holder):
            time.sleep(delta.total_seconds() + 1)

        decision, claimed = decide_during_held_lock(engine, None, hold_past_the_boundary)
        assert decision.trigger
        assert claimed is not None
        assert claimed.claimed_at >= finished_at + COOLDOWN
    finally:
        low, high = end - timedelta(minutes=10), end + timedelta(minutes=1)
        with engine.begin() as conn:
            if claimed is not None:
                conn.execute(e.delete().where(e.c.id == claimed.id))
            for table in (tables.monitoring_passes, tables.monitoring_metrics):
                conn.execute(table.delete().where(table.c.window_end.between(low, high)))


@pytest.mark.integration
def test_pg_decision_error_rows_are_unique_per_window_and_code(pg):
    from jerisk.monitoring.rules import record_decision_error

    engine, base = pg
    with engine.begin() as conn:
        assert record_decision_error(conn, base, "decision_failed", {"error_type": "X"})
        assert not record_decision_error(conn, base, "decision_failed", {"error_type": "X"})
    errors = [e for e in decision_errors(engine) if e["window_end"] == base]
    assert len(errors) == 1


@pytest.mark.integration
def test_default_claim_clock_is_the_database_clock(pg):
    engine, base = pg
    assert_clean(engine, None, base, base)
    with engine.connect() as conn:
        claimed = claim_window(conn, base, ["drift_above_threshold"])
        claimed_at, db_now = conn.execute(
            sa.select(tables.retraining_events.c.claimed_at, sa.func.now()).where(
                tables.retraining_events.c.id == claimed.id
            )
        ).one()
        assert claimed.claimed_at == claimed_at
        assert abs(db_now - claimed_at) < timedelta(minutes=1)
        conn.commit()  # end the read's transaction
        with conn.begin():
            assert take_ownership(conn, claimed.id, claimed_at, 1, "run-1")
            assert mark_trained(
                conn, claimed.id, flow_run_id="run-1", run_id="r", new_version="2", promoted=False
            )
        finished_at, db_after = conn.execute(
            sa.select(tables.retraining_events.c.finished_at, sa.func.now()).where(
                tables.retraining_events.c.id == claimed.id
            )
        ).one()
    # The outcome is dated by the same database clock as the claim.
    assert claimed_at <= finished_at and abs(db_after - finished_at) < timedelta(minutes=1)


@pytest.mark.integration
def test_pg_per_attempt_expiry_and_the_expired_lookup(pg):
    """The expiry anchor, the last-reason condition and the bounded lookup on Postgres."""
    engine, base = pg
    assert_clean(engine, base, base, base)

    def minutes(n):
        return base + timedelta(minutes=n)

    with engine.connect() as conn:
        event_id = claim_window(conn, base, ["drift_above_threshold"], clock=lambda: base).id
    with engine.begin() as conn:
        assert mark_submitted(conn, event_id, 1, "run-1", clock=lambda: base)
        assert rules.resubmit(conn, event_id, "submitted", 1, clock=lambda: minutes(55))
        assert take_ownership(conn, event_id, base, 2, "run-2", clock=lambda: minutes(65))
        assert rules.confirm_ownership(conn, event_id, "run-2", "run-x", clock=lambda: minutes(65))
        assert rules.read_event(conn, event_id).registering_at is None
        assert rules.confirm_ownership(
            conn, event_id, "run-2", "run-x", final=True, clock=lambda: minutes(66)
        )
        assert to_utc(rules.read_event(conn, event_id).registering_at) == minutes(66)
        assert event_id in [b.id for b in rules.blocking_events(conn, minutes(70))]
        assert event_id not in [b.id for b in rules.blocking_events(conn, minutes(115))]
        assert mark_failed(
            conn, event_id, "claim_expired", states=("training",), clock=lambda: minutes(116)
        )
        found = rules.expired_registrations(conn, clock=lambda: minutes(120))
        assert event_id in [r.id for r in found]
        later = rules.expired_registrations(conn, clock=lambda: base + rules.EXPIRED_LOOKUP_PERIOD)
        assert event_id in [r.id for r in later]
        boundary = minutes(116) + rules.EXPIRED_LOOKUP_PERIOD
        assert event_id not in [
            r.id for r in rules.expired_registrations(conn, clock=lambda: boundary)
        ]
        outcome = {"run_id": "run-x", "new_version": "7", "promoted": False}
        assert not rules.record_registry_outcome(
            conn, event_id, state="failed", attempt=2, last_reasons=("training_lost",), **outcome
        )
        lost = conn.execute(
            tables.retraining_events.insert().values(
                window_end=minutes(5),
                state="training",
                claimed_at=base,
                attempt_started_at=base,
                run_id="run-y",
                reasons=["drift_above_threshold"],
            )
        ).inserted_primary_key[0]
        assert mark_failed(
            conn, lost, "training_lost", states=("training",), clock=lambda: minutes(116)
        )
        found = rules.expired_registrations(conn, clock=lambda: minutes(120))
        assert {event_id, lost} <= {r.id for r in found}
        assert mark_failed(
            conn,
            lost,
            "registry_lookup_failed",
            states=("failed",),
            last_reasons=rules.LATE_LOOKUP_REASONS,
            clock=lambda: minutes(121),
        )
        found = rules.expired_registrations(conn, clock=lambda: minutes(122))
        assert lost not in [r.id for r in found]
        assert rules.record_registry_outcome(
            conn,
            event_id,
            state="failed",
            attempt=2,
            last_reasons=rules.LATE_LOOKUP_REASONS,
            clock=lambda: minutes(120),
            **outcome,
        )
    row = event(engine, event_id)
    assert (row["state"], row["new_version"]) == ("trained", "7")
    assert row["reasons"] == ["drift_above_threshold", "claim_expired"]
    assert event(engine, lost)["reasons"] == [
        "drift_above_threshold",
        "training_lost",
        "registry_lookup_failed",
    ]


def test_reconciliation_waits_for_final_promotion_evidence(training_env, monkeypatch):
    from jerisk.monitoring import flow as monitor
    from jerisk.registry import promotion_lock

    first_read = threading.Event()
    version = SimpleNamespace(version="2", run_id="run", tags={})

    def search(query):
        first_read.set()
        return [SimpleNamespace(version=version.version, run_id=version.run_id, tags={})]

    registry = SimpleNamespace(
        search_model_versions=search,
        get_model_version=lambda *_: version,
        get_registered_model=lambda _: SimpleNamespace(aliases={"production": "1"}),
    )
    monkeypatch.setattr(monitor.mlflow, "MlflowClient", lambda: registry)
    with promotion_lock(), pytest.raises(monitor._PromotionPending):
        monitor.find_event_version(1, NOW)
    assert first_read.is_set()
    version.tags["promoted"] = "true"
    assert monitor.find_event_version(1, NOW).promoted is True


@pytest.mark.integration
def test_pg_null_window_errors_serialize(pg):
    engine, base = pg
    code = "decision_failed"
    d = tables.retraining_decision_errors
    ready = threading.Event()

    def insert():
        with engine.begin() as conn:
            ready.set()
            return rules.record_decision_error(conn, None, code, {}, clock=lambda: base)

    try:
        with ThreadPoolExecutor(1) as pool:
            with engine.begin() as conn:
                assert rules.record_decision_error(conn, None, code, {}, clock=lambda: base)
                future = pool.submit(insert)
                assert ready.wait(5)
                # Wait until the second backend is actually blocked by this transaction.
                pid = conn.scalar(sa.text("select pg_backend_pid()"))
                until = time.monotonic() + 5
                while not conn.scalar(
                    sa.text(
                        "select exists(select from pg_stat_activity where :pid = any(pg_blocking_pids(pid)))"
                    ),
                    {"pid": pid},
                ):
                    assert time.monotonic() < until
                    time.sleep(0.02)
            assert future.result(timeout=5) is False
    finally:
        with engine.begin() as conn:
            conn.execute(
                d.delete().where(
                    d.c.window_end.is_(None), d.c.occurred_at == base, d.c.code == code
                )
            )


def test_prefect_untrusted_tls_is_a_permanent_submission_failure(untrusted_https_url):
    from jerisk.monitoring.flow import submission_outcome

    with pytest.raises(httpx.ConnectError) as failure:
        httpx.get(untrusted_https_url, trust_env=False)
    assert submission_outcome(failure.value) == "refused"
