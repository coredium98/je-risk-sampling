"""Monitoring metrics computed on the jerisk side (Task 9a).

Traffic is cut into tumbling windows of ``size_minutes`` on a fixed grid (window ``k`` covers
``[k * size, (k + 1) * size)`` since the Unix epoch, UTC). Each entry counts once, in the window
of its latest prediction (``predictions_latest``: latest ``scored_at``, then highest ``id``).
A window is listed only once it is closed: ``now >= end + CLOSE_GRACE_SEC``, a margin for
scoring transactions that commit a little after their ``scored_at``.

Late-commit limit: the API sets ``scored_at`` before its transaction commits. A prediction
committed more than ``CLOSE_GRACE_SEC`` (10 s) after its ``scored_at`` can land in a window that
was already prepared; it is then never measured (the next window starts after it), and a
data pass already written is never rewritten. Scoring transactions take milliseconds, so this
needs a stalled database.

Two passes per window, each written once by ``jerisk.monitoring.flow``:

- data pass, at close: the window's status (``insufficient_data`` below ``MIN_ENTRIES``
  entries, else ``ok``) and the first-digit test against the scoring version's reference bundle;
  the feature table for Evidently is built with that version's own model (``window_features``);
- performance pass, once labels are mature (``performance_ready``): label coverage, the
  performance status (``insufficient_data`` below ``MIN_ENTRIES`` released labels,
  ``single_class`` when they are all equal, else ``ok``) and the top-K hit rate at the
  production budget, over the entries with a released label only.

The drift share, its calibrated threshold, precision and recall are computed by Evidently in
the ``monitoring`` container from the prepared tables (``jerisk.monitoring.tables``). A
performance pass with status ``ok`` can still carry a null precision: when no entry has
``score >= 0.5``, precision is undefined and its row has ``details.reason =
"no_predicted_positive"`` (dashboards and alerts must handle that case). Drift never reads
``ground_truth.is_injected``: the scored population is measured blind.
"""

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

import numpy as np
import pandas as pd
import sqlalchemy as sa
from sqlalchemy.engine import Connection

from jerisk.api import db as api_db
from jerisk.data.schema import TRAINING_COLUMNS
from jerisk.evaluation.topk import production_k, topk_hit_rate
from jerisk.features.build import entry_amounts
from jerisk.features.digits import DigitTestResult, digit_profile_test
from jerisk.monitoring.tables import ground_truth
from jerisk.registry import ReferenceBundle
from jerisk.training.risk_model import RiskModel

WINDOW_MINUTES = 5
MIN_ENTRIES = 300  # Review Focus 4: below this, both detectors return insufficient_data
CLOSE_GRACE_SEC = 10
MATURITY_MARGIN_SEC = 60
DEFAULT_LABEL_DELAY_SEC = 180  # the simulator's LABEL_DELAY_SEC default
PREDICTION_THRESHOLD = 0.5  # Evidently's predicted label: score >= 0.5
MAX_CATEGORIES = 10  # feature_kinds: at most this many distinct values is categorical

DriftStatus = Literal["ok", "insufficient_data"]
PerfStatus = Literal["ok", "insufficient_data", "single_class"]
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class Window:
    start: datetime
    end: datetime
    n_entries: int


@dataclass(frozen=True)
class WindowData:
    """A window and its entries: ``posting_id``, ``score`` and ``label`` (released only, else
    ``<NA>``); the data pass also has ``scored_at``, ``model_version``, ``header``, ``lines``."""

    window: Window
    entries: pd.DataFrame

    @property
    def start(self) -> datetime:
        return self.window.start

    @property
    def end(self) -> datetime:
        return self.window.end

    @property
    def released_count(self) -> int:
        return int(self.entries["label"].notna().sum())


@dataclass(frozen=True)
class DataMetrics:
    n_entries: int
    drift_status: DriftStatus
    digit: DigitTestResult


@dataclass(frozen=True)
class PerformanceMetrics:
    labelled_entries: int
    label_coverage: float
    perf_status: PerfStatus
    topk_hit_rate: float | None  # None unless perf_status is "ok"
    k: int | None  # production budget over the labelled entries, None unless "ok"


def to_utc(value: datetime) -> datetime:
    """Database timestamps as aware UTC (SQLite returns them naive, in UTC)."""
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _latest_predictions(since: datetime | None):
    """Latest prediction per ``posting_id`` (all of its predictions ranked), from ``since``."""
    p = api_db.predictions
    ranked = sa.select(
        p.c.posting_id,
        p.c.scored_at,
        p.c.model_version,
        p.c.score,
        sa.func.row_number()
        .over(partition_by=p.c.posting_id, order_by=(p.c.scored_at.desc(), p.c.id.desc()))
        .label("rank"),
    )
    if since is not None:
        recent = sa.select(p.c.posting_id).where(p.c.scored_at >= since)
        ranked = ranked.where(p.c.posting_id.in_(recent))
    ranked = ranked.subquery()
    query = sa.select(
        ranked.c.posting_id, ranked.c.scored_at, ranked.c.model_version, ranked.c.score
    ).where(ranked.c.rank == 1)
    if since is not None:
        query = query.where(ranked.c.scored_at >= since)
    return query, ranked


def _window_start(scored_at: datetime, size: timedelta) -> datetime:
    return _EPOCH + ((to_utc(scored_at) - _EPOCH) // size) * size


def tumbling_windows(
    conn: Connection,
    size_minutes: int = WINDOW_MINUTES,
    now: datetime | None = None,
    since: datetime | None = None,
) -> list[Window]:
    """Closed windows holding at least one entry, oldest first, keyed by ``end``.

    ``since`` (a window boundary) skips windows that start before it.
    """
    size = timedelta(minutes=size_minutes)
    now = datetime.now(UTC) if now is None else to_utc(now)
    query, _ = _latest_predictions(since)
    counts: Counter[datetime] = Counter(
        _window_start(row.scored_at, size) for row in conn.execute(query)
    )
    grace = timedelta(seconds=CLOSE_GRACE_SEC)
    return [
        Window(start, start + size, n)
        for start, n in sorted(counts.items())
        if now >= start + size + grace
    ]


def load_window(conn: Connection, window: Window, now: datetime) -> WindowData:
    """Entries of ``window`` (latest prediction per ``posting_id``) with their stored entry and
    their label when it is released (``released_at <= now``)."""
    now = to_utc(now)
    query, ranked = _latest_predictions(window.start)
    query = query.where(ranked.c.scored_at < window.end).subquery()
    e, g = api_db.scored_entries, ground_truth
    released = sa.select(g.c.posting_id, g.c.label).where(g.c.released_at <= now).subquery()
    rows = conn.execute(
        sa.select(
            query.c.posting_id,
            query.c.scored_at,
            query.c.model_version,
            query.c.score,
            e.c.header,
            e.c.lines,
            released.c.label,
        )
        .join(e, e.c.posting_id == query.c.posting_id)
        .outerjoin(released, released.c.posting_id == query.c.posting_id)
        .order_by(query.c.posting_id)
    ).all()
    columns = ["posting_id", "scored_at", "model_version", "score", "header", "lines", "label"]
    entries = pd.DataFrame([tuple(r) for r in rows], columns=columns)
    entries["scored_at"] = entries["scored_at"].map(to_utc)
    entries["label"] = entries["label"].astype("Int64")
    return WindowData(window, entries)


def scoring_version(versions: pd.Series) -> str:
    """The version that scored most entries; ties go to the latest (highest) version."""
    counts = versions.astype(str).value_counts()
    tied = counts[counts == counts.max()].index
    return max(tied, key=int)


def entry_lines(entries: pd.DataFrame) -> pd.DataFrame:
    """Ledger lines (``TRAINING_COLUMNS``) of stored entries, typed as the API types them."""
    rows = [
        {**header, **line}
        for header, lines in zip(entries["header"], entries["lines"])
        for line in lines
    ]
    df = pd.DataFrame(rows, columns=list(TRAINING_COLUMNS))
    for column in ("posting_date", "document_date", "entered_date"):
        df[column] = pd.to_datetime(df[column], format="ISO8601")
    return df


def window_features(entries: pd.DataFrame, model: RiskModel) -> pd.DataFrame:
    """Entry features as ``model`` sees them (its own reference and tiers), by ``posting_id``."""
    return model.features(entry_lines(entries))


def feature_kinds(reference: pd.DataFrame) -> tuple[list[str], list[str]]:
    """``(numerical, categorical)`` columns of a reference feature table, in its order.

    Categorical: ``first_digit`` and every column with at most ``MAX_CATEGORIES`` distinct
    reference values: 0/1 indicators (accounts, users, flags), tax rates and line counts are
    discrete codes, not magnitudes. Everything else (amounts, percentiles, hours, delays) is
    numerical. Evidently computes correlations over the numerical columns of each window; a
    near-constant discrete column (``tax_rate_max`` is 0.19 on 99% of entries) would often be
    constant within a window and make that correlation undefined.
    """
    categorical = [
        c
        for c in reference.columns
        if c == "first_digit" or reference[c].nunique(dropna=False) <= MAX_CATEGORIES
    ]
    numerical = [c for c in reference.columns if c not in categorical]
    return numerical, categorical


def compute_data_metrics(window: WindowData, bundle: ReferenceBundle) -> DataMetrics:
    """Status and first-digit test of a window, against the scoring version's bundle."""
    n = len(window.entries)
    status: DriftStatus = "insufficient_data" if n < MIN_ENTRIES else "ok"
    if n == 0:
        return DataMetrics(0, status, DigitTestResult("insufficient_data", None, 0))
    amounts = entry_amounts(entry_lines(window.entries))
    digit = digit_profile_test(amounts, bundle.digit_profile, bundle.mad_threshold, MIN_ENTRIES)
    return DataMetrics(n, status, digit)


def performance_ready(
    window: Window | WindowData, now: datetime, label_delay_sec: int = DEFAULT_LABEL_DELAY_SEC
) -> bool:
    """Labels of a window are mature at ``end + label_delay_sec + MATURITY_MARGIN_SEC``."""
    return to_utc(now) >= window.end + timedelta(seconds=label_delay_sec + MATURITY_MARGIN_SEC)


def compute_performance_metrics(window: WindowData) -> PerformanceMetrics:
    """Coverage, status and top-K hit rate over the window's entries with a released label."""
    entries = window.entries
    labelled = entries[entries["label"].notna()]
    n = len(labelled)
    coverage = n / len(entries) if len(entries) else 0.0
    if n < MIN_ENTRIES:
        return PerformanceMetrics(n, coverage, "insufficient_data", None, None)
    labels = pd.Series(labelled["label"].astype(int).to_numpy(), index=labelled["posting_id"])
    if labels.nunique() < 2:
        return PerformanceMetrics(n, coverage, "single_class", None, None)
    scores = pd.Series(labelled["score"].astype(float).to_numpy(), index=labels.index)
    k = production_k(n)
    return PerformanceMetrics(n, coverage, "ok", topk_hit_rate(scores, labels, k), k)


def as_json_records(frame: pd.DataFrame) -> list[dict]:
    """Rows as JSON-safe dicts (Python numbers; NaN as null)."""
    clean = frame.astype(object).where(frame.notna(), None)
    return [
        {k: (v.item() if isinstance(v, np.generic) else v) for k, v in row.items()}
        for row in clean.to_dict(orient="records")
    ]
