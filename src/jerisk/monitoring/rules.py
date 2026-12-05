"""The retraining rule (Task 9b): only audited data enters training.

Trigger: retraining fires exactly when the "Possible manipulation — investigate" population
alert would (``grafana/provisioning/alerting/alerts.yml``, rule uid ``population-drift``), at
the moment of the claim, by the claim's clock. ``latest_measured_window`` identifies the
window to judge: the latest fully measured window (a ``data`` pass with status ``ok`` that has
an ``ok`` ``drift_share`` row from the ``monitoring`` container) without a ``decision_failed``
row in ``retraining_decision_errors``. ``judge_window`` triggers when it is at most
``ALERT_MAX_AGE`` old, its version is known, it has at least ``ALERT_MIN_ENTRIES`` entries,
the previous window (``ALERT_PREVIOUS_WINDOW`` earlier) was a data pass of the same version,
that version's ``drift_share`` threshold is ``ok`` and alerts, and the drift share is strictly
above it. The first-digit test never triggers: a ``fail`` on the triggering window is recorded
as ``digit_fail``, as context only.

Claim: ``decide_and_claim`` takes a Postgres advisory lock, reads the reference time once the
lock is held (the database clock), judges the window at that time, and records a ``claimed``
event (``UNIQUE(window_end)``) unless a recent event blocks it (the cooldown): a ``trained`` or
``failed`` event finished within the cooldown (owner decision 2026-12-05: a failure waits the
same 15 minutes as a success, so a deterministic failure is not retried every window), or a
``claimed``, ``submitted`` or ``training`` event younger than ``CLAIM_EXPIRY``. Expired events
never block.

States: ``claimed`` (decided, not yet accepted by Prefect) -> ``submitted`` (Prefect returned
the flow run of this ``attempt``) -> ``training`` (a worker owns the event) -> ``trained`` |
``failed``. A worker owns an event only for its ``claimed_at`` and ``attempt`` and only while
the claim has not expired; the monitoring flow reconciles the other cases
(``jerisk.monitoring.flow.retraining_step``).

Training data: ``released_training_lines`` rebuilds the stored entries whose ground truth was
released by the event's ``claimed_at``, one row per stored line, with the entry's label and
marking. Retrained is not promoted: training registers a new version and the promotion gate
(``jerisk.registry.register_and_promote``) decides the ``production`` alias.

Every reason, refusal and error code is a literal written at its site, never derived from a
message.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import pandas as pd
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import Connection

from jerisk.api import db as api_db
from jerisk.data.schema import TRAINING_COLUMNS
from jerisk.monitoring import tables as t
from jerisk.monitoring.metrics import entry_lines, to_utc

# The population alert's criteria (alerts.yml, rule uid "population-drift"; PR #29).
ALERT_MIN_ENTRIES = 600
ALERT_MAX_AGE = timedelta(minutes=15)
ALERT_PREVIOUS_WINDOW = timedelta(minutes=5)

COOLDOWN = timedelta(minutes=15)
CLAIM_EXPIRY = timedelta(minutes=60)
MAX_ATTEMPTS = 3  # submissions of one event, the first included
# pg_advisory_xact_lock key serialising claims across monitoring runs ("jerisk" in ASCII).
CLAIM_LOCK_KEY = 0x6A657269736B
# A decision error without an identified window is recorded at most once per this period.
UNKNOWN_WINDOW_ERROR_PERIOD = timedelta(hours=1)

CLAIMED, SUBMITTED, TRAINING, TRAINED, FAILED = (
    "claimed",
    "submitted",
    "training",
    "trained",
    "failed",
)
ACTIVE = (CLAIMED, SUBMITTED, TRAINING)
DECISION_FAILED = "decision_failed"
UNKNOWN_MODEL_VERSION = "unknown"  # jerisk.monitoring.flow.UNKNOWN_MODEL_VERSION
LINE_COLUMNS = [*TRAINING_COLUMNS, "label", "marking"]
# Tags identifying a retraining on its MLflow run and registered version.
EVENT_TAG, CLAIMED_AT_TAG = "retraining_event_id", "retraining_claimed_at"

Clock = Callable[[], datetime] | None


@dataclass(frozen=True)
class RetrainDecision:
    trigger: bool
    window_end: datetime | None  # the window judged, None when none is measured
    model_version: str | None
    reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ClaimedEvent:
    id: int
    claimed_at: datetime  # aware UTC, the claim's reference time and the training cutoff
    attempt: int = 1


def claim_stamp(claimed_at: datetime) -> str:
    """``claimed_at`` as a fixed-width UTC string, used in idempotency keys and tags."""
    return f"{to_utc(claimed_at):%Y%m%dT%H%M%S%fZ}"


class RetrainDecisionFailed(Exception):
    """The decision failed; ``window_end`` is the window being judged, None when the failure
    came before a window was identified. Raised ``from`` the original error."""

    def __init__(self, window_end: datetime | None):
        super().__init__(f"retraining decision failed (window {window_end})")
        self.code = DECISION_FAILED
        self.window_end = window_end


class RetrainingEventRefused(Exception):
    """The training run refused the event; ``code`` is one of ``retraining_event_invalid``,
    ``retraining_event_already_started``, ``retraining_event_superseded``, ``claim_expired``,
    written literally at the site that decides it."""

    def __init__(self, event_id: int, code: str):
        super().__init__(f"retraining event {event_id} refused: {code}")
        self.code = code
        self.event_id = event_id


class NoReleasedLabels(Exception):
    """No stored entry had its ground truth released by the event's ``claimed_at``."""

    def __init__(self, event_id: int):
        super().__init__(f"retraining event {event_id}: no label released by its claim")
        self.code = "no_released_labels"
        self.event_id = event_id


class RetrainingEventNotClaimed(Exception):
    """The training outcome could not be recorded: the event had left ``training``."""

    def __init__(self, event_id: int):
        super().__init__(f"retraining event {event_id} was no longer training at the outcome")
        self.code = "retraining_event_not_claimed"
        self.event_id = event_id


# --- clocks -------------------------------------------------------------------------------


def reference_time(conn: Connection, clock: Clock = None) -> datetime:
    """``clock()`` when given (tests), else the database clock on Postgres
    (``clock_timestamp()``, the wall clock at this statement, not the transaction's start),
    else the Python clock."""
    if clock is not None:
        return to_utc(clock())
    if conn.dialect.name == "postgresql":
        return to_utc(conn.execute(sa.text("SELECT clock_timestamp()")).scalar_one())
    return datetime.now(UTC)


def _clock_value(conn: Connection, clock: Clock):
    """The same clock as ``reference_time``, as a value for a statement: on Postgres without
    an injected clock, ``clock_timestamp()`` evaluated by the statement itself."""
    if clock is None and conn.dialect.name == "postgresql":
        return sa.func.clock_timestamp()
    return reference_time(conn, clock)


def _not_expired(conn: Connection, clock: Clock):
    e = t.retraining_events
    return e.c.claimed_at > _clock_value(conn, clock) - CLAIM_EXPIRY


# --- the decision -------------------------------------------------------------------------


def latest_measured_window(conn: Connection, now: datetime):
    """The latest fully measured window at ``now`` that has no ``decision_failed`` row, as a
    row ``(window_end, model_version, n_entries, value)``; None when there is none."""
    p, m, d = t.monitoring_passes, t.monitoring_metrics, t.retraining_decision_errors
    failed = sa.exists().where(d.c.window_end == p.c.window_end, d.c.code == DECISION_FAILED)
    return conn.execute(
        sa.select(p.c.window_end, p.c.model_version, p.c.n_entries, m.c.value)
        .join(
            m,
            sa.and_(
                m.c.window_end == p.c.window_end,
                m.c.kind == "drift",
                m.c.metric == "drift_share",
                m.c.status == "ok",
            ),
        )
        .where(p.c.kind == "data", p.c.status == "ok", p.c.window_end <= now, ~failed)
        .order_by(p.c.window_end.desc())
        .limit(1)
    ).first()


def judge_window(conn: Connection, latest, now: datetime) -> RetrainDecision:
    """Judge the window ``latest`` (from ``latest_measured_window``) at ``now`` as the
    population alert does (module docstring)."""
    p, m = t.monitoring_passes, t.monitoring_metrics
    end, version = to_utc(latest.window_end), latest.model_version

    def no(code: str) -> RetrainDecision:
        return RetrainDecision(False, end, version, [code])

    if end < now - ALERT_MAX_AGE:
        return no("window_stale")
    if version == UNKNOWN_MODEL_VERSION:
        return no("version_unknown")
    if latest.n_entries < ALERT_MIN_ENTRIES:
        return no("too_few_entries")
    previous = conn.execute(
        sa.select(p.c.window_end).where(
            p.c.kind == "data",
            p.c.window_end == end - ALERT_PREVIOUS_WINDOW,
            p.c.model_version == version,
        )
    ).first()
    if previous is None:
        return no("first_window_of_version")
    th = t.monitoring_thresholds
    threshold = conn.execute(
        sa.select(th.c.value).where(
            th.c.model_version == version,
            th.c.metric == "drift_share",
            th.c.status == "ok",
            th.c.alerts.is_(True),
        )
    ).scalar()
    if threshold is None:
        return no("threshold_unavailable")
    if latest.value is None or not latest.value > threshold:
        return no("drift_not_above")
    reasons = ["drift_above_threshold"]
    digit = conn.execute(
        sa.select(m.c.status).where(
            m.c.window_end == end, m.c.kind == "data", m.c.metric == "digit_mad"
        )
    ).scalar()
    if digit == "fail":
        reasons.append("digit_fail")
    return RetrainDecision(True, end, version, reasons)


def should_retrain(conn: Connection, now: datetime) -> RetrainDecision:
    """The decision at ``now``, as a pure read (tests and logs). The claim never uses it:
    ``decide_and_claim`` decides again under the lock, at the claim's own clock."""
    now = to_utc(now)
    latest = latest_measured_window(conn, now)
    if latest is None:
        return RetrainDecision(False, None, None, ["no_measured_window"])
    return judge_window(conn, latest, now)


def _decide(conn: Connection, now: datetime) -> RetrainDecision:
    """``should_retrain`` with its failures wrapped in ``RetrainDecisionFailed``, carrying the
    window being judged once it is identified."""
    try:
        latest = latest_measured_window(conn, now)
    except Exception as exc:
        raise RetrainDecisionFailed(None) from exc
    if latest is None:
        return RetrainDecision(False, None, None, ["no_measured_window"])
    try:
        return judge_window(conn, latest, now)
    except Exception as exc:
        raise RetrainDecisionFailed(to_utc(latest.window_end)) from exc


def _lock(conn: Connection) -> None:
    if conn.dialect.name == "postgresql":
        conn.execute(sa.text("SELECT pg_advisory_xact_lock(:key)"), {"key": CLAIM_LOCK_KEY})


def _claim_locked(
    conn: Connection, window_end: datetime, reasons: list[str], at: datetime, cooldown: timedelta
) -> ClaimedEvent | None:
    """Insert the ``claimed`` event at reference time ``at`` unless the window is taken or the
    cooldown blocks it. Runs inside the caller's transaction, under the lock."""
    e = t.retraining_events
    window_end = to_utc(window_end)
    taken = conn.execute(sa.select(e.c.id).where(e.c.window_end == window_end)).first()
    if taken is not None:
        return None
    blocking = conn.execute(
        sa.select(e.c.id).where(
            sa.or_(
                sa.and_(e.c.state.in_([TRAINED, FAILED]), e.c.finished_at > at - cooldown),
                sa.and_(e.c.state.in_(ACTIVE), e.c.claimed_at > at - CLAIM_EXPIRY),
            )
        )
    ).first()
    if blocking is not None:
        return None
    inserted = conn.execute(
        e.insert().values(
            window_end=window_end, state=CLAIMED, claimed_at=at, reasons=list(reasons), attempt=1
        )
    )
    return ClaimedEvent(int(inserted.inserted_primary_key[0]), at, 1)


def decide_and_claim(
    conn: Connection, *, cooldown: timedelta = COOLDOWN, clock: Clock = None
) -> tuple[RetrainDecision, ClaimedEvent | None]:
    """Decide and claim in one transaction: the decision and the event claimed, if any.

    ``conn`` must not be inside a transaction. In order: take the advisory lock (Postgres),
    read the reference time (``reference_time``: the database clock after the lock wait, or
    ``clock()``), judge the latest measured window at that time, then, when it triggers, apply
    the cooldown and insert the claim (``claim_window``'s rules), all at that one time. A
    measurement that expired, or a newer normal measurement committed, while this run waited
    therefore prevents the claim.

    A failure of the decision itself raises ``RetrainDecisionFailed`` (with the window being
    judged, once identified) from the original error; the transaction is rolled back.

    Isolation: the advisory lock orders concurrent claims only under READ COMMITTED (the
    Postgres default, used by every engine here). Each statement then sees the rows committed
    before it started, so the reads after the lock see the other run's claim and any newer
    measurement. Under REPEATABLE READ or SERIALIZABLE the snapshot would be taken at the lock
    statement, before the wait, and the reads could miss them.
    """
    with conn.begin():
        _lock(conn)
        at = reference_time(conn, clock)
        decision = _decide(conn, at)
        if not decision.trigger:
            return decision, None
        return decision, _claim_locked(conn, decision.window_end, decision.reasons, at, cooldown)


def claim_window(
    conn: Connection,
    window_end: datetime,
    reasons: list[str],
    cooldown: timedelta = COOLDOWN,
    *,
    clock: Clock = None,
) -> ClaimedEvent | None:
    """Claim ``window_end`` without deciding, in one transaction, under the lock; the event.

    Tests and tooling only: the monitoring run claims through ``decide_and_claim``. The
    reference time is read once the lock is held (``reference_time``); it is the event's
    ``claimed_at`` and the end of both cooldown windows. None when the window already has an
    event, or when a ``trained`` or ``failed`` event finished less than ``cooldown`` ago or an
    active (``claimed``, ``submitted``, ``training``) event is younger than ``CLAIM_EXPIRY``
    (strictly: an event exactly that old no longer blocks). Events dated after the reference
    time block too. Outcomes date ``finished_at`` with the same clock.
    """
    with conn.begin():
        _lock(conn)
        at = reference_time(conn, clock)
        return _claim_locked(conn, window_end, reasons, at, cooldown)


def record_decision_error(
    conn: Connection,
    window_end: datetime | None,
    code: str,
    details: dict,
    *,
    clock: Clock = None,
) -> bool:
    """Record a permanent decision error; False when it was already recorded.

    One row per ``(window_end, code)`` (unique index). Without a window (``window_end`` None),
    at most one row per code per ``UNKNOWN_WINDOW_ERROR_PERIOD``, checked here.
    """
    d = t.retraining_decision_errors
    at = reference_time(conn, clock)
    row = {"occurred_at": at, "window_end": None, "code": code, "details": details}
    if window_end is None:
        recent = conn.execute(
            sa.select(d.c.id).where(
                d.c.window_end.is_(None),
                d.c.code == code,
                d.c.occurred_at > at - UNKNOWN_WINDOW_ERROR_PERIOD,
            )
        ).first()
        if recent is not None:
            return False
        conn.execute(d.insert().values(**row))
        return True
    dialect = {"postgresql": postgresql, "sqlite": sqlite}[conn.dialect.name]
    inserted = conn.execute(
        dialect.insert(d)
        .values(**{**row, "window_end": to_utc(window_end)})
        .on_conflict_do_nothing(index_elements=["window_end", "code"])
        .returning(d.c.id)
    ).first()
    return inserted is not None


# --- event transitions ----------------------------------------------------------------------


def read_event(conn: Connection, event_id: int):
    """The event row, or None."""
    e = t.retraining_events
    return conn.execute(sa.select(e).where(e.c.id == event_id)).first()


def active_events(conn: Connection) -> list:
    """The ``claimed``, ``submitted`` and ``training`` events, oldest first."""
    e = t.retraining_events
    return conn.execute(sa.select(e).where(e.c.state.in_(ACTIVE)).order_by(e.c.id)).all()


def is_expired(conn: Connection, claimed_at: datetime, clock: Clock = None) -> bool:
    """True when a claim made at ``claimed_at`` has expired at the reference time."""
    return to_utc(claimed_at) <= reference_time(conn, clock) - CLAIM_EXPIRY


def _update(conn: Connection, event_id: int, where, **values) -> bool:
    e = t.retraining_events
    updated = conn.execute(e.update().where(e.c.id == event_id, *where).values(**values))
    return updated.rowcount == 1


def mark_submitted(
    conn: Connection, event_id: int, attempt: int, flow_run_id: str, *, clock: Clock = None
) -> bool:
    """``claimed`` -> ``submitted`` for ``attempt``, with the flow run Prefect returned; False
    when the event has moved on (a worker may already own it)."""
    e = t.retraining_events
    return _update(
        conn,
        event_id,
        [e.c.state == CLAIMED, e.c.attempt == attempt],
        state=SUBMITTED,
        flow_run_id=flow_run_id,
        submitted_at=_clock_value(conn, clock),
    )


def take_ownership(
    conn: Connection,
    event_id: int,
    claimed_at: datetime,
    attempt: int,
    flow_run_id: str,
    *,
    clock: Clock = None,
) -> bool:
    """The worker's ownership, in one conditional UPDATE: ``claimed`` or ``submitted`` ->
    ``training`` with ``started_at`` and this worker's ``flow_run_id``, only for this
    ``claimed_at`` and ``attempt`` and while the claim has not expired (``CLAIM_EXPIRY``, by
    the reference clock). False otherwise (``refusal_code`` says why)."""
    e = t.retraining_events
    return _update(
        conn,
        event_id,
        [
            e.c.state.in_([CLAIMED, SUBMITTED]),
            e.c.claimed_at == to_utc(claimed_at),
            e.c.attempt == attempt,
            _not_expired(conn, clock),
        ],
        state=TRAINING,
        started_at=_clock_value(conn, clock),
        flow_run_id=flow_run_id,
    )


def refusal_code(
    conn: Connection, event_id: int, claimed_at: datetime, attempt: int, *, clock: Clock = None
) -> str:
    """Why ``take_ownership`` refused, as a literal code; an expired ``claimed`` or
    ``submitted`` event is marked ``failed`` with ``claim_expired`` on the way.

    - ``retraining_event_invalid``: no such event, or it failed for another reason;
    - ``retraining_event_superseded``: another ``claimed_at`` (a database reset) or attempt;
    - ``retraining_event_already_started``: a worker owns or trained it;
    - ``claim_expired``: the claim expired.
    """
    row = read_event(conn, event_id)
    if row is None:
        return "retraining_event_invalid"
    if to_utc(row.claimed_at) != to_utc(claimed_at) or row.attempt != attempt:
        return "retraining_event_superseded"
    if row.state in (TRAINING, TRAINED):
        return "retraining_event_already_started"
    if is_expired(conn, row.claimed_at, clock):
        if row.state in (CLAIMED, SUBMITTED):
            mark_failed(conn, event_id, "claim_expired", states=(CLAIMED, SUBMITTED), clock=clock)
            return "claim_expired"
        if row.state == FAILED and "claim_expired" in row.reasons:
            return "claim_expired"
    return "retraining_event_invalid"


def confirm_ownership(
    conn: Connection, event_id: int, flow_run_id: str, run_id: str, *, clock: Clock = None
) -> bool:
    """Record the MLflow run on the event if this worker still owns it: ``training``, its own
    ``flow_run_id``, claim not expired. False otherwise (nothing may be registered)."""
    e = t.retraining_events
    return _update(
        conn,
        event_id,
        [e.c.state == TRAINING, e.c.flow_run_id == flow_run_id, _not_expired(conn, clock)],
        run_id=run_id,
    )


def release_ownership(conn: Connection, event_id: int, flow_run_id: str) -> bool:
    """``training`` -> ``submitted`` after a transient input failure: ``started_at`` cleared,
    ``claimed_at`` (the cutoff) and ``attempt`` kept, so reconciliation resubmits it."""
    e = t.retraining_events
    return _update(
        conn,
        event_id,
        [e.c.state == TRAINING, e.c.flow_run_id == flow_run_id],
        state=SUBMITTED,
        started_at=None,
    )


def mark_trained(
    conn: Connection,
    event_id: int,
    *,
    flow_run_id: str,
    run_id: str,
    new_version: str,
    promoted: bool,
    clock: Clock = None,
) -> bool:
    """``training`` -> ``trained`` with the training outcome, only by the owning flow run;
    False otherwise. ``finished_at`` comes from the claim's clock."""
    e = t.retraining_events
    return _update(
        conn,
        event_id,
        [e.c.state == TRAINING, e.c.flow_run_id == flow_run_id],
        state=TRAINED,
        finished_at=_clock_value(conn, clock),
        run_id=run_id,
        new_version=new_version,
        promoted=promoted,
    )


def record_registry_outcome(
    conn: Connection,
    event_id: int,
    *,
    state: str,
    attempt: int,
    run_id: str,
    new_version: str,
    promoted: bool,
    clock: Clock = None,
) -> bool:
    """Reconciliation: ``state`` -> ``trained`` from a registered version found in MLflow,
    if the event is still in ``state`` at ``attempt``."""
    e = t.retraining_events
    return _update(
        conn,
        event_id,
        [e.c.state == state, e.c.attempt == attempt],
        state=TRAINED,
        finished_at=_clock_value(conn, clock),
        run_id=run_id,
        new_version=new_version,
        promoted=promoted,
    )


def resubmit(conn: Connection, event_id: int, attempt: int) -> bool:
    """Reconciliation: a ``submitted`` event at ``attempt`` whose run ended without training
    goes back to ``claimed`` with the next attempt (same ``claimed_at``, the cutoff)."""
    e = t.retraining_events
    return _update(
        conn,
        event_id,
        [e.c.state == SUBMITTED, e.c.attempt == attempt],
        state=CLAIMED,
        attempt=attempt + 1,
        flow_run_id=None,
        submitted_at=None,
        started_at=None,
    )


def mark_failed(
    conn: Connection,
    event_id: int,
    code: str,
    *,
    states: tuple[str, ...] = (CLAIMED,),
    attempt: int | None = None,
    flow_run_id: str | None = None,
    clock: Clock = None,
) -> bool:
    """Move an event in one of ``states`` (and at ``attempt`` / owned by ``flow_run_id`` when
    given) to ``failed``, appending the literal ``code`` to its reasons; False otherwise.
    ``finished_at`` comes from the claim's clock."""
    e = t.retraining_events
    where = [e.c.state.in_(states)]
    if attempt is not None:
        where.append(e.c.attempt == attempt)
    if flow_run_id is not None:
        where.append(e.c.flow_run_id == flow_run_id)
    row = conn.execute(sa.select(e.c.reasons).where(e.c.id == event_id, *where)).first()
    if row is None:
        return False
    return _update(
        conn,
        event_id,
        where,
        state=FAILED,
        finished_at=_clock_value(conn, clock),
        reasons=[*row.reasons, code],
    )


# --- training data ------------------------------------------------------------------------


def released_training_lines(conn: Connection, cutoff: datetime) -> pd.DataFrame:
    """Stored entries whose ground truth was released by ``cutoff``, as training lines.

    One row per stored line (``scored_entries`` header + lines), each with its entry's
    ``label`` and ``marking`` from ``ground_truth`` (joined on ``posting_id``, the key of both
    tables). Injected entries are included: they are audited, labelled fabrications. Columns
    are exactly ``[*TRAINING_COLUMNS, "label", "marking"]``.
    """
    s, g = api_db.scored_entries, t.ground_truth
    rows = conn.execute(
        sa.select(s.c.posting_id, s.c.header, s.c.lines, g.c.label, g.c.marking)
        .join(g, g.c.posting_id == s.c.posting_id)
        .where(g.c.released_at <= to_utc(cutoff))
        .order_by(s.c.posting_id)
    ).all()
    entries = pd.DataFrame(
        [tuple(r) for r in rows], columns=["posting_id", "header", "lines", "label", "marking"]
    )
    lines = entry_lines(entries)
    labels = entries[["posting_id", "label", "marking"]].astype({"label": int, "marking": int})
    return lines.merge(labels, on="posting_id", how="left", validate="many_to_one")[LINE_COLUMNS]
