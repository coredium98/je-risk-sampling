"""The retraining rule (Task 9b): only audited data enters training.

Trigger: retraining fires exactly when the "Possible manipulation — investigate" population
alert would (``grafana/provisioning/alerting/alerts.yml``, rule uid ``population-drift``).
``should_retrain`` takes the latest fully measured window (a ``data`` pass with status ``ok``
that has an ``ok`` ``drift_share`` row from the ``monitoring`` container) at most
``ALERT_MAX_AGE`` old, and triggers when its version is known, it has at least
``ALERT_MIN_ENTRIES`` entries, the previous window (``ALERT_PREVIOUS_WINDOW`` earlier) was a
data pass of the same version, that version's ``drift_share`` threshold is ``ok`` and alerts,
and the drift share is strictly above it. The first-digit test never triggers: a ``fail`` on
the triggering window is recorded as ``digit_fail``, as context only.

Claim: ``claim_window`` records a ``claimed`` event per window (``UNIQUE(window_end)``), under
a Postgres advisory lock, unless a recent event blocks it (the cooldown): a ``trained`` or
``failed`` event finished within the cooldown (owner decision 2026-12-05: a failure waits the
same 15 minutes as a success, so a deterministic failure is not retried every window), or a
``claimed`` event younger than ``CLAIM_EXPIRY``, all counted back from the claim's own clock
(the database clock, read under the lock), not from the monitoring run's start time. Stale
claims never block (a training run that died without reporting).

Training data: ``released_training_lines`` rebuilds the stored entries whose ground truth was
released by the event's ``claimed_at``, one row per stored line, with the entry's label and
marking. Retrained is not promoted: training registers a new version and the promotion gate
(``jerisk.registry.register_and_promote``) decides the ``production`` alias.

Every reason code is a literal written at its site, never derived from a message.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import pandas as pd
import sqlalchemy as sa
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
# pg_advisory_xact_lock key serialising claims across monitoring runs ("jerisk" in ASCII).
CLAIM_LOCK_KEY = 0x6A657269736B

CLAIMED, TRAINED, FAILED = "claimed", "trained", "failed"
UNKNOWN_MODEL_VERSION = "unknown"  # jerisk.monitoring.flow.UNKNOWN_MODEL_VERSION
LINE_COLUMNS = [*TRAINING_COLUMNS, "label", "marking"]


@dataclass(frozen=True)
class RetrainDecision:
    trigger: bool
    window_end: datetime | None  # the window judged, None when none is measured
    model_version: str | None
    reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ClaimedEvent:
    id: int
    claimed_at: datetime  # aware UTC, the claim's reference time


class RetrainingEventInvalid(Exception):
    """The training run was given an event that is unknown or not ``claimed``."""

    def __init__(self, event_id: int):
        super().__init__(f"retraining event {event_id} is unknown or not claimed")
        self.code = "retraining_event_invalid"
        self.event_id = event_id


class NoReleasedLabels(Exception):
    """No stored entry had its ground truth released by the event's ``claimed_at``."""

    def __init__(self, event_id: int):
        super().__init__(f"retraining event {event_id}: no label released by its claim")
        self.code = "no_released_labels"
        self.event_id = event_id


class RetrainingEventNotClaimed(Exception):
    """The training outcome could not be recorded: the event had left ``claimed``."""

    def __init__(self, event_id: int):
        super().__init__(f"retraining event {event_id} was no longer claimed at the outcome")
        self.code = "retraining_event_not_claimed"
        self.event_id = event_id


def should_retrain(conn: Connection, now: datetime) -> RetrainDecision:
    """Judge the latest fully measured window as the population alert does (module docstring).

    The cooldown is not checked here: ``claim_window`` enforces it under the lock.
    """
    now = to_utc(now)
    p, m = t.monitoring_passes, t.monitoring_metrics
    latest = conn.execute(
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
        .where(p.c.kind == "data", p.c.status == "ok", p.c.window_end <= now)
        .order_by(p.c.window_end.desc())
        .limit(1)
    ).first()
    if latest is None:
        return RetrainDecision(False, None, None, ["no_measured_window"])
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


def claim_window(
    conn: Connection,
    window_end: datetime,
    reasons: list[str],
    cooldown: timedelta = COOLDOWN,
    *,
    clock: Callable[[], datetime] | None = None,
) -> ClaimedEvent | None:
    """Record a ``claimed`` event for ``window_end``, in one transaction; its id and
    ``claimed_at``.

    ``conn`` must not be inside a transaction. The claim's reference time is read once the
    lock is held: ``clock()`` when given (tests), else the database clock on Postgres
    (``clock_timestamp()``, read after ``pg_advisory_xact_lock``) or the Python clock
    elsewhere. It is the event's ``claimed_at`` and the end of both cooldown windows, so an
    event committed by a concurrent run or a training run that finished while this monitoring
    run was busy is always counted.

    None when the window already has an event, or when a ``trained`` or ``failed`` event
    finished less than ``cooldown`` ago or a ``claimed`` event is younger than
    ``CLAIM_EXPIRY`` (strictly: an event exactly that old no longer blocks). Events dated
    after the reference time block too. ``mark_trained`` and ``mark_failed`` date
    ``finished_at`` with the same clock, so the cooldown compares two readings of one clock.

    Isolation: the advisory lock orders concurrent claims only under READ COMMITTED (the
    Postgres default, used by every engine here). Each statement then sees the rows committed
    before it started, so the cooldown check after the lock sees the other run's claim. Under
    REPEATABLE READ or SERIALIZABLE the snapshot would be taken at the lock statement, before
    the wait, and the check could miss that claim.
    """
    window_end = to_utc(window_end)
    e = t.retraining_events
    with conn.begin():
        postgres = conn.dialect.name == "postgresql"
        if postgres:
            conn.execute(sa.text("SELECT pg_advisory_xact_lock(:key)"), {"key": CLAIM_LOCK_KEY})
        if clock is not None:
            at = clock()
        elif postgres:
            at = conn.execute(sa.text("SELECT clock_timestamp()")).scalar_one()
        else:
            at = datetime.now(UTC)
        at = to_utc(at)
        taken = conn.execute(sa.select(e.c.id).where(e.c.window_end == window_end)).first()
        if taken is not None:
            return None
        blocking = conn.execute(
            sa.select(e.c.id).where(
                sa.or_(
                    sa.and_(e.c.state.in_([TRAINED, FAILED]), e.c.finished_at > at - cooldown),
                    sa.and_(e.c.state == CLAIMED, e.c.claimed_at > at - CLAIM_EXPIRY),
                )
            )
        ).first()
        if blocking is not None:
            return None
        inserted = conn.execute(
            e.insert().values(
                window_end=window_end, state=CLAIMED, claimed_at=at, reasons=list(reasons)
            )
        )
        return ClaimedEvent(int(inserted.inserted_primary_key[0]), at)


def read_event(conn: Connection, event_id: int):
    """The event row, or None."""
    e = t.retraining_events
    return conn.execute(sa.select(e).where(e.c.id == event_id)).first()


def _finished_at(conn: Connection, clock: Callable[[], datetime] | None):
    """The value for ``finished_at``: ``clock()`` when given (tests), else the database clock
    on Postgres (``clock_timestamp()``, evaluated in the UPDATE), else the Python clock; the
    same clock as ``claim_window``'s reference time."""
    if clock is not None:
        return to_utc(clock())
    if conn.dialect.name == "postgresql":
        return sa.func.clock_timestamp()
    return datetime.now(UTC)


def mark_trained(
    conn: Connection,
    event_id: int,
    *,
    run_id: str,
    new_version: str,
    promoted: bool,
    clock: Callable[[], datetime] | None = None,
) -> bool:
    """Move a ``claimed`` event to ``trained`` with the training outcome; False otherwise.
    ``finished_at`` comes from the claim's clock (``_finished_at``)."""
    e = t.retraining_events
    updated = conn.execute(
        e.update()
        .where(e.c.id == event_id, e.c.state == CLAIMED)
        .values(
            state=TRAINED,
            finished_at=_finished_at(conn, clock),
            run_id=run_id,
            new_version=new_version,
            promoted=promoted,
        )
    )
    return updated.rowcount == 1


def mark_failed(
    conn: Connection,
    event_id: int,
    code: str,
    *,
    clock: Callable[[], datetime] | None = None,
) -> bool:
    """Move a ``claimed`` event to ``failed``, appending the literal ``code`` to its reasons;
    False when the event is unknown or not ``claimed``. ``finished_at`` comes from the claim's
    clock (``_finished_at``)."""
    e = t.retraining_events
    row = conn.execute(
        sa.select(e.c.reasons).where(e.c.id == event_id, e.c.state == CLAIMED)
    ).first()
    if row is None:
        return False
    updated = conn.execute(
        e.update()
        .where(e.c.id == event_id, e.c.state == CLAIMED)
        .values(state=FAILED, finished_at=_finished_at(conn, clock), reasons=[*row.reasons, code])
    )
    return updated.rowcount == 1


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
