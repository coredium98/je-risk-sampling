"""Evidently metrics of the prepared monitoring windows (Task 9a), in their own container.

Evidently 0.7.23 does not import with pandas 3 (evidentlyai/evidently#1974), so it runs here on
pandas 2, apart from ``jerisk``; this module never imports ``jerisk``. The flows container
(``jerisk.monitoring.flow``) closes the windows and writes the prepared tables; every
``MONITORING_INTERVAL_SEC`` seconds (default 120) this loop:

- for each data pass without a ``drift`` row, runs ``DataDriftPreset`` with the window's
  features as current data and the scoring version's reference table as reference data, and
  writes ``drift_share`` and ``drifted_columns``;
- for each performance pass without a ``classification`` row, runs ``Precision`` and
  ``Recall`` on the entries with a released label (target ``label``, predicted label
  ``score >= 0.5``) and writes ``precision`` and ``recall``;
- for each model version whose calibration has no threshold yet, computes the drift share of
  its calibration windows (200 windows of 300 label-0 entries of the 2023 holdout's calibration
  half, prepared by the flows container) with the same ``DataDriftPreset`` and writes their
  0.99 quantile to ``monitoring_thresholds``, with ``q``, ``n_windows``, ``window_size``,
  ``seed`` and every window's share in ``details``. This replaces a fixed drift threshold.
  Alert rule for consumers (Task 9b/10): a window's drift alerts when its ``drift_share`` is
  **strictly above** its version's threshold ``value`` (both rows with status ``ok``). A drift
  share is a multiple of 1/(number of columns), so a clean window often equals the threshold
  exactly (4/44 on the full DIB model); ``>=`` would turn those ties into false alarms.
  Selected by the 2026-12-04 study on the full 2024 replay (see the Task 9a report).

Each row's ``status`` is the pass's status, copied: a pass that is not ``ok`` (an
``insufficient_data`` or ``unavailable`` window, a ``single_class`` performance pass) gets its
rows with a null value, the pass's ``reason`` code in ``details`` when it has one, and Evidently
is not run. The one exception: an ``ok`` pass whose stored rows are fewer than its recorded
count gets ``unavailable`` rows with ``window_rows_incomplete``, and Evidently is not run. Each
``(window_end, kind)`` is written once (``ON CONFLICT DO NOTHING``, one transaction). When no
entry is predicted positive, precision is undefined: an ``ok`` performance pass then has a null
precision with ``details.reason = "no_predicted_positive"`` (scikit-learn would otherwise report
0 with a warning); dashboards and alerts must handle a null value under status ``ok``.

Failures are told apart by type and code, never by message. Only a transient failure
(``is_transient``: the database unreachable or its connection lost, or a transient SQLSTATE:
class 08 or 53, 57P01, 57P02, 57P03, 40001, 40P01) leaves an item pending; the next run
retries it. Any other database error (55000, 58P01, a constraint violation, ...) is permanent. Every other failure is permanent: the item is written once as ``unavailable`` with a literal
reason code (a specific code where the input is known to be invalid, ``processing_failed`` for
any other error, Evidently's included), the error is logged with its traceback, and the item is
never retried, so it blocks neither the next item nor a later run.

Pinned release: Evidently 0.7.23, https://github.com/evidentlyai/evidently/releases/tag/v0.7.23.
Tagged implementation of what this module calls:
https://github.com/evidentlyai/evidently/blob/v0.7.23/src/evidently/presets/drift.py#L24
(``DataDriftPreset``),
https://github.com/evidentlyai/evidently/blob/v0.7.23/src/evidently/metrics/column_statistics.py#L530
(``ValueDrift``) and #L748 (``DriftedColumnsCount``),
https://github.com/evidentlyai/evidently/blob/v0.7.23/src/evidently/metrics/classification.py#L392
(``Precision``) and #L433 (``Recall``).
Metric documentation (the site is not versioned per release; read for 0.7.x):
https://docs.evidentlyai.com/metrics/preset_data_drift,
https://docs.evidentlyai.com/metrics/customize_data_drift,
https://docs.evidentlyai.com/docs/library/data_definition,
https://docs.evidentlyai.com/docs/library/output_formats,
https://docs.evidentlyai.com/metrics/all_metrics.
"""

import logging
import math
import os
import time
from datetime import UTC, datetime
from importlib.metadata import version

import numpy as np
import pandas as pd
import sqlalchemy as sa
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.metrics import Precision, Recall
from evidently.presets import DataDriftPreset
from sqlalchemy.dialects import postgresql, sqlite

logger = logging.getLogger("monitoring")

DRIFT, CLASSIFICATION = "drift", "classification"
UNAVAILABLE = "unavailable"
DATA_PASS, PERFORMANCE_PASS = "data", "performance"
PREDICTION_THRESHOLD = 0.5
DEFAULT_INTERVAL_SEC = 120
EVIDENTLY_VERSION = version("evidently")

_JSON = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")
_TS = sa.DateTime(timezone=True)

# The tables this container reads and writes, as created by db/init.sql (subset of columns).
metadata = sa.MetaData()
monitoring_metrics = sa.Table(
    "monitoring_metrics",
    metadata,
    sa.Column("window_end", _TS, primary_key=True),
    sa.Column("kind", sa.Text, primary_key=True),
    sa.Column("metric", sa.Text, primary_key=True),
    sa.Column("value", sa.Float),
    sa.Column("status", sa.Text, nullable=False),
    sa.Column("details", _JSON, nullable=False),
)
monitoring_references = sa.Table(
    "monitoring_references",
    metadata,
    sa.Column("model_version", sa.Text, primary_key=True),
    sa.Column("numerical_columns", _JSON, nullable=False),
    sa.Column("categorical_columns", _JSON, nullable=False),
    sa.Column("indicator_columns", _JSON, nullable=False),
)
monitoring_reference_rows = sa.Table(
    "monitoring_reference_rows",
    metadata,
    sa.Column("model_version", sa.Text, primary_key=True),
    sa.Column("posting_id", sa.Text, primary_key=True),
    sa.Column("features", _JSON, nullable=False),
)
monitoring_passes = sa.Table(
    "monitoring_passes",
    metadata,
    sa.Column("window_end", _TS, primary_key=True),
    sa.Column("kind", sa.Text, primary_key=True),
    sa.Column("model_version", sa.Text, nullable=False),
    sa.Column("n_entries", sa.Integer, nullable=False),
    sa.Column("status", sa.Text, nullable=False),
    sa.Column("details", _JSON, nullable=False, default=dict),
)
monitoring_calibrations = sa.Table(
    "monitoring_calibrations",
    metadata,
    sa.Column("model_version", sa.Text, primary_key=True),
    sa.Column("status", sa.Text, nullable=False),
    sa.Column("q", sa.Float, nullable=False),
    sa.Column("n_windows", sa.Integer, nullable=False),
    sa.Column("window_size", sa.Integer, nullable=False),
    sa.Column("seed", sa.Integer, nullable=False),
    sa.Column("details", _JSON, nullable=False, default=dict),
)
monitoring_calibration_rows = sa.Table(
    "monitoring_calibration_rows",
    metadata,
    sa.Column("model_version", sa.Text, primary_key=True),
    sa.Column("posting_id", sa.Text, primary_key=True),
    sa.Column("features", _JSON, nullable=False),
)
monitoring_calibration_windows = sa.Table(
    "monitoring_calibration_windows",
    metadata,
    sa.Column("model_version", sa.Text, primary_key=True),
    sa.Column("window_index", sa.Integer, primary_key=True),
    sa.Column("posting_ids", _JSON, nullable=False),
)
monitoring_thresholds = sa.Table(
    "monitoring_thresholds",
    metadata,
    sa.Column("model_version", sa.Text, primary_key=True),
    sa.Column("metric", sa.Text, primary_key=True),
    sa.Column("value", sa.Float),
    sa.Column("status", sa.Text, nullable=False),
    sa.Column("alerts", sa.Boolean, nullable=False),
    sa.Column("q", sa.Float, nullable=False),
    sa.Column("n_windows", sa.Integer, nullable=False),
    sa.Column("window_size", sa.Integer, nullable=False),
    sa.Column("seed", sa.Integer, nullable=False),
    sa.Column("details", _JSON, nullable=False),
    sa.Column("created_at", _TS, nullable=False),
)
monitoring_window_rows = sa.Table(
    "monitoring_window_rows",
    metadata,
    sa.Column("window_end", _TS, primary_key=True),
    sa.Column("posting_id", sa.Text, primary_key=True),
    sa.Column("score", sa.Float, nullable=False),
    sa.Column("features", _JSON, nullable=False),
)
monitoring_window_labels = sa.Table(
    "monitoring_window_labels",
    metadata,
    sa.Column("window_end", _TS, primary_key=True),
    sa.Column("posting_id", sa.Text, primary_key=True),
    sa.Column("label", sa.Integer, nullable=False),
)


# --- Evidently ------------------------------------------------------------------------------


def drift_result(
    current: pd.DataFrame,
    reference: pd.DataFrame,
    numerical: list[str],
    categorical: list[str],
) -> dict:
    """``DataDriftPreset`` of ``current`` against ``reference``, with Evidently's defaults.

    Returns ``share`` and ``count`` (the preset's ``DriftedColumnsCount``) and, per column, the
    drift method, its value and its threshold (the preset's ``ValueDrift`` rows).
    """
    columns = numerical + categorical
    definition = DataDefinition(numerical_columns=numerical, categorical_columns=categorical)
    # Positional indexes: Evidently plots drift against the index, which must not be text.
    # errstate: a numerical column that is constant within a window (realistic for 300 entries)
    # makes the correlation matrix Evidently computes for its dataset widget 0/0, which numpy
    # reports as an "invalid value" warning. The drift share and the per-column drift tests do
    # not use that matrix, so the invalid operation is ignored here, explicitly, and the result
    # is the same whether warnings are printed (production) or raised (the tests).
    with np.errstate(invalid="ignore"):
        snapshot = Report([DataDriftPreset()]).run(
            Dataset.from_pandas(
                current[columns].reset_index(drop=True), data_definition=definition
            ),
            Dataset.from_pandas(
                reference[columns].reset_index(drop=True), data_definition=definition
            ),
        )
    result: dict = {"columns": {}}
    for metric in snapshot.dict()["metrics"]:
        config = metric["config"]
        if config["type"] == "evidently:metric_v2:DriftedColumnsCount":
            result["share"] = float(metric["value"]["share"])
            result["count"] = int(metric["value"]["count"])
        elif config["type"] == "evidently:metric_v2:ValueDrift":
            result["columns"][config["column"]] = {
                "method": config["method"],
                "threshold": config["threshold"],
                "value": float(metric["value"]),
            }
    if "share" not in result:
        raise RuntimeError("DataDriftPreset returned no DriftedColumnsCount result")
    return result


def classification_result(labelled: pd.DataFrame) -> dict:
    """Precision and recall of ``score >= 0.5`` against ``label`` (Evidently metrics).

    ``labelled`` must hold both classes (the performance pass is ``ok``). Precision is None when
    no entry is predicted positive.
    """
    frame = pd.DataFrame(
        {
            "label": labelled["label"].astype(int).to_numpy(),
            "prediction": (labelled["score"].astype(float) >= PREDICTION_THRESHOLD)
            .astype(int)
            .to_numpy(),
        }
    )
    predicted_positive = int(frame["prediction"].sum())
    if predicted_positive == 0:
        # Evidently computes precision with scikit-learn even for Recall alone, which warns and
        # reports 0 when nothing is predicted positive. Precision is undefined there and recall
        # is exactly 0 (both classes are present, none is caught), so Evidently is not run.
        return {"precision": None, "recall": 0.0, "n": len(frame), "predicted_positive": 0}
    definition = DataDefinition(
        classification=[BinaryClassification(target="label", prediction_labels="prediction")],
        categorical_columns=["label", "prediction"],
    )
    snapshot = Report([Precision(), Recall()]).run(
        Dataset.from_pandas(frame, data_definition=definition), None
    )
    values = {}
    for metric in snapshot.dict()["metrics"]:
        kind = metric["config"]["type"]
        if kind == "evidently:metric_v2:Precision":
            values["precision"] = float(metric["value"])
        elif kind == "evidently:metric_v2:Recall":
            values["recall"] = float(metric["value"])
    if set(values) != {"precision", "recall"}:
        raise RuntimeError(f"the classification report returned {sorted(values)}")
    return {
        "precision": values["precision"],
        "recall": values["recall"],
        "n": len(frame),
        "predicted_positive": predicted_positive,
    }


# --- database -------------------------------------------------------------------------------


def _insert_ignoring_conflicts(conn, table=monitoring_metrics):
    """``INSERT ... ON CONFLICT DO NOTHING`` on the table's primary key (Postgres or SQLite)."""
    dialects = {"postgresql": postgresql, "sqlite": sqlite}
    if conn.dialect.name not in dialects:
        raise ValueError(f"unsupported database dialect {conn.dialect.name!r}")
    keys = [column.name for column in table.primary_key.columns]
    return dialects[conn.dialect.name].insert(table).on_conflict_do_nothing(index_elements=keys)


def _pending(conn, pass_kind: str, metric_kind: str) -> list:
    """Passes of ``pass_kind`` that have no ``metric_kind`` row yet, oldest first."""
    p, m = monitoring_passes, monitoring_metrics
    written = sa.select(m.c.window_end).where(
        m.c.kind == metric_kind, m.c.window_end == p.c.window_end
    )
    return conn.execute(
        sa.select(p).where(p.c.kind == pass_kind, ~sa.exists(written)).order_by(p.c.window_end)
    ).all()


# Failures that may clear on their own (the database unreachable, its connection lost or a
# pool timeout): the item is left pending and the next run retries it. Nothing else is retried.
# A driver error (OperationalError, InterfaceError, ...) is transient only by
# _is_transient_database_error, never by its type alone.
TRANSIENT_ERRORS = (
    sa.exc.DisconnectionError,
    sa.exc.TimeoutError,
    ConnectionError,
    TimeoutError,
)


# PostgreSQL SQLSTATEs that may clear on their own: connection exceptions (class 08),
# insufficient resources (class 53), an administrator or crash shutdown, a server not yet
# accepting connections, and a serialization failure or deadlock (retrying the transaction is
# the documented remedy). Every other SQLSTATE (55000, 58P01, ...) is permanent. The same rule
# is in jerisk.monitoring.flow, which this module cannot import.
TRANSIENT_SQLSTATE_CLASSES = ("08", "53")
TRANSIENT_SQLSTATES = ("57P01", "57P02", "57P03", "40001", "40P01")


def _is_transient_database_error(exc: BaseException) -> bool:
    """True for a SQLAlchemy driver error that may clear on its own: a connection SQLAlchemy
    marked invalidated (a disconnect), a SQLSTATE listed above, or an ``OperationalError`` or
    ``InterfaceError`` without any SQLSTATE: psycopg sets none when no session was established,
    whether the server was unreachable or refused the connection (a wrong password or a missing
    database also arrive this way). Such a failure is retried because, without a connection,
    nothing can be written, not even an ``unavailable`` row. psycopg does not tell these cases
    apart. A wrong password or a missing database needs an operator to fix the configuration;
    until then no window can be recorded in that database, and the same error is logged on
    every run. Decided on the error's type, flag and ``orig.sqlstate`` only, never on a
    message."""
    if not isinstance(exc, sa.exc.DBAPIError):
        return False
    if exc.connection_invalidated:
        return True
    sqlstate = getattr(exc.orig, "sqlstate", None)
    if sqlstate is None:
        return isinstance(exc, sa.exc.OperationalError | sa.exc.InterfaceError)
    return sqlstate[:2] in TRANSIENT_SQLSTATE_CLASSES or sqlstate in TRANSIENT_SQLSTATES


def is_transient(exc: BaseException) -> bool:
    """True when ``exc`` or an exception it was raised from is a ``TRANSIENT_ERRORS`` or a
    transient database error (``_is_transient_database_error``).

    The chain (``__cause__``, else ``__context__``) is followed, as a driver error may be wrapped
    in another exception; the decision is made on types and codes only, never on a message.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, TRANSIENT_ERRORS) or _is_transient_database_error(current):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


PROCESSING_FAILED = "processing_failed"  # any permanent error without a more specific code


class InputUnavailable(Exception):
    """Prepared inputs that can never give a metric; ``code`` is written literally at each raise
    site and stored as ``details.reason`` with status ``unavailable`` (never derived from a
    message). ``run_once`` writes any other permanent error as ``processing_failed`` and leaves
    only transient failures (``is_transient``) pending."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _is_number(value) -> bool:
    """True for a finite JSON number a float can hold (never a boolean)."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        try:
            return math.isfinite(float(value))
        except OverflowError:  # a JSON integer beyond float range
            return False
    return isinstance(value, float) and math.isfinite(value)


def _is_count(value) -> bool:
    """True for an integer of at least 1 (never a boolean)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _is_feature_value(value, indicator: bool) -> bool:
    """True for a finite JSON number a float can hold. A boolean is accepted only in a 0/1
    indicator column (declared by the flows container in ``indicator_columns``), never as an
    amount, a digit or a count."""
    if isinstance(value, bool):
        return indicator
    return _is_number(value)


def _features(
    rows,
    numerical: list[str],
    categorical: list[str],
    empty_code: str,
    indicators: frozenset[str],
    index=None,
) -> pd.DataFrame:
    """Feature rows as a numeric frame of ``numerical + categorical``, validated value by value
    before pandas sees them, so that no stored value can be coerced (a boolean amount), overflow
    (an integer beyond float range) or raise: every invalid input is the permanent
    ``features_invalid``, never a retry."""
    if not rows:
        raise InputUnavailable(empty_code)
    if any(not isinstance(row.features, dict) for row in rows):
        # A stored JSON null, list or scalar can never be a feature row: permanent, not retried.
        raise InputUnavailable("features_invalid")
    columns = numerical + categorical
    expected = set(columns)
    if any(expected - set(row.features) for row in rows):
        raise InputUnavailable("features_missing")
    if not all(
        _is_feature_value(row.features[c], c in indicators) for row in rows for c in columns
    ):
        raise InputUnavailable("features_invalid")
    frame = pd.DataFrame([row.features for row in rows], columns=columns, index=index)
    return frame.astype(float)


def _write(engine, prepared, kind: str, values: dict, status: str | None = None) -> None:
    rows = [
        {
            "window_end": prepared.window_end,
            "kind": kind,
            "metric": metric,
            "value": value,
            "status": prepared.status if status is None else status,
            "details": metric_details,
        }
        for metric, (value, metric_details) in values.items()
    ]
    with engine.begin() as conn:
        conn.execute(_insert_ignoring_conflicts(conn), rows)


def _write_nulls(engine, prepared, kind: str, metrics: tuple[str, ...], details, status=None):
    _write(engine, prepared, kind, {m: (None, details) for m in metrics}, status)


def _reason(row) -> dict:
    """The row's literal ``reason`` code, when it has one (``unavailable`` passes).

    ``details`` must be a JSON object and its ``reason``, when present, a string: a stored value
    of another shape is the permanent ``details_invalid``."""
    if not isinstance(row.details, dict):
        raise InputUnavailable("details_invalid")
    reason = row.details.get("reason")
    if reason is None:
        return {}
    if not isinstance(reason, str):
        raise InputUnavailable("details_invalid")
    return {"reason": reason}


# Statuses the flows container writes; any other stored status is the permanent status_invalid.
DATA_STATUSES = ("ok", "insufficient_data", UNAVAILABLE)
PERFORMANCE_STATUSES = ("ok", "insufficient_data", "single_class", UNAVAILABLE)
CALIBRATION_STATUSES = ("ok", UNAVAILABLE)


def _status(row, allowed: tuple[str, ...]) -> str:
    if row.status not in allowed:
        raise InputUnavailable("status_invalid")
    return row.status


def _columns(ref) -> tuple[list[str], list[str], frozenset[str]]:
    """The stored column lists: ``numerical`` and ``categorical`` are lists of strings, not both
    empty, no name twice (within a list or across both); ``indicator_columns`` (the 0/1 flags
    declared by the flows container from the feature code, never inferred from values) is a
    list of distinct strings, each one a categorical column. Anything else (null, a string, a
    nested list, an unknown or numerical indicator) is ``columns_invalid``.
    """
    numerical, categorical = ref.numerical_columns, ref.categorical_columns
    indicators = ref.indicator_columns
    if not all(isinstance(v, list) for v in (numerical, categorical, indicators)):
        raise InputUnavailable("columns_invalid")
    columns = numerical + categorical
    if (
        not columns
        or not all(isinstance(c, str) for c in columns + indicators)
        or len(set(columns)) != len(columns)
        or len(set(indicators)) != len(indicators)
        or not set(indicators) <= set(categorical)
    ):
        raise InputUnavailable("columns_invalid")
    return numerical, categorical, frozenset(indicators)


def _reference(engine, version: str, references: dict):
    """``(numerical, categorical, indicators, reference features)`` of a version, cached per
    run (an ``InputUnavailable`` included)."""
    if version not in references:
        with engine.connect() as conn:
            ref = conn.execute(
                sa.select(monitoring_references).where(
                    monitoring_references.c.model_version == version
                )
            ).first()
            rows = conn.execute(
                sa.select(monitoring_reference_rows.c.features).where(
                    monitoring_reference_rows.c.model_version == version
                )
            ).all()
        try:
            if ref is None:
                raise InputUnavailable("reference_missing")
            numerical, categorical, indicators = _columns(ref)
            frame = _features(rows, numerical, categorical, "reference_missing", indicators)
            references[version] = (numerical, categorical, indicators, frame)
        except InputUnavailable as exc:
            references[version] = exc
    cached = references[version]
    if isinstance(cached, InputUnavailable):
        raise cached
    return cached


DRIFT_METRICS = ("drift_share", "drifted_columns")
CLASSIFICATION_METRICS = ("precision", "recall")


def _drift_details(prepared) -> dict:
    return {"model_version": prepared.model_version, "evidently_version": EVIDENTLY_VERSION}


def drift_unavailable(engine, prepared, code: str) -> None:
    """Write the ``drift`` rows of a data pass as ``unavailable`` with the literal ``code``."""
    details = {**_drift_details(prepared), "reason": code}
    _write_nulls(engine, prepared, DRIFT, DRIFT_METRICS, details, UNAVAILABLE)


def drift_pass(engine, prepared, references: dict) -> None:
    """Write the ``drift`` rows of one data pass."""
    try:
        details = {**_drift_details(prepared), **_reason(prepared)}
        if _status(prepared, DATA_STATUSES) != "ok":
            _write_nulls(engine, prepared, DRIFT, DRIFT_METRICS, details)
            return
        numerical, categorical, indicators, reference = _reference(
            engine, prepared.model_version, references
        )
        with engine.connect() as conn:
            rows = conn.execute(
                sa.select(monitoring_window_rows.c.features).where(
                    monitoring_window_rows.c.window_end == prepared.window_end
                )
            ).all()
        if len(rows) != prepared.n_entries:
            raise InputUnavailable("window_rows_incomplete")
        current = _features(rows, numerical, categorical, "window_empty", indicators)
    except InputUnavailable as exc:
        logger.warning("window %s: drift unavailable (%s)", prepared.window_end, exc.code)
        drift_unavailable(engine, prepared, exc.code)
        return
    result = drift_result(current, reference, numerical, categorical)
    full = {**details, "n_current": len(current), "n_reference": len(reference)}
    _write(
        engine,
        prepared,
        DRIFT,
        {
            "drift_share": (result["share"], {**full, "columns": result["columns"]}),
            "drifted_columns": (result["count"], full),
        },
    )


def _labelled(rows) -> pd.DataFrame:
    """Scores and released labels of an ``ok`` performance pass, validated."""
    if not rows:
        raise InputUnavailable("labels_missing")
    frame = pd.DataFrame(rows, columns=["score", "label"])
    if not frame["label"].isin([0, 1]).all():
        raise InputUnavailable("labels_invalid")
    if frame["label"].nunique() < 2:
        raise InputUnavailable("labels_single_class")
    scores = pd.to_numeric(frame["score"], errors="coerce")
    if not (np.isfinite(scores) & scores.between(0, 1)).all():
        raise InputUnavailable("scores_invalid")
    return frame


def _classification_details(prepared) -> dict:
    return {
        "model_version": prepared.model_version,
        "evidently_version": EVIDENTLY_VERSION,
        "prediction_threshold": PREDICTION_THRESHOLD,
    }


def classification_unavailable(engine, prepared, code: str) -> None:
    """Write the ``classification`` rows of a performance pass as ``unavailable`` with the
    literal ``code``."""
    details = {**_classification_details(prepared), "reason": code}
    _write_nulls(engine, prepared, CLASSIFICATION, CLASSIFICATION_METRICS, details, UNAVAILABLE)


def classification_pass(engine, prepared) -> None:
    """Write the ``classification`` rows of one performance pass."""
    r, lab = monitoring_window_rows, monitoring_window_labels
    try:
        details = {**_classification_details(prepared), **_reason(prepared)}
        if _status(prepared, PERFORMANCE_STATUSES) != "ok":
            _write_nulls(engine, prepared, CLASSIFICATION, CLASSIFICATION_METRICS, details)
            return
        with engine.connect() as conn:
            rows = conn.execute(
                sa.select(r.c.score, lab.c.label)
                .outerjoin(
                    lab, (lab.c.window_end == r.c.window_end) & (lab.c.posting_id == r.c.posting_id)
                )
                .where(r.c.window_end == prepared.window_end)
            ).all()
            # The data pass records the original population even if rows disappeared
            # before the performance pass was prepared.
            passes = monitoring_passes
            original_count = conn.scalar(
                sa.select(passes.c.n_entries).where(
                    passes.c.kind == DATA_PASS, passes.c.window_end == prepared.window_end
                )
            )
        if len(rows) != prepared.n_entries or (
            original_count is not None and len(rows) != original_count
        ):
            raise InputUnavailable("window_rows_incomplete")
        labelled = _labelled([row for row in rows if row.label is not None])
    except InputUnavailable as exc:
        logger.warning("window %s: classification unavailable (%s)", prepared.window_end, exc.code)
        classification_unavailable(engine, prepared, exc.code)
        return
    result = classification_result(labelled)
    full = {**details, "n": result["n"], "predicted_positive": result["predicted_positive"]}
    precision_details = (
        full if result["precision"] is not None else {**full, "reason": "no_predicted_positive"}
    )
    _write(
        engine,
        prepared,
        CLASSIFICATION,
        {"precision": (result["precision"], precision_details), "recall": (result["recall"], full)},
    )


def calibrated_threshold(shares: list[float], q: float) -> float:
    """The ``q``-quantile of the calibration windows' drift shares (``numpy.quantile``,
    linear interpolation, as the MAD threshold)."""
    return float(np.quantile(np.asarray(shares, dtype=float), q))


def _check_calibration_parameters(calibration) -> None:
    """``q`` a finite number in [0, 1]; ``n_windows`` and ``window_size`` integers >= 1."""
    q = calibration.q
    if not (_is_number(q) and 0 <= q <= 1):
        raise InputUnavailable("calibration_invalid")
    if not (_is_count(calibration.n_windows) and _is_count(calibration.window_size)):
        raise InputUnavailable("calibration_invalid")


def _calibration_inputs(engine, calibration, references: dict):
    """Reference, population features and windows of a calibration, validated."""
    _check_calibration_parameters(calibration)
    version = calibration.model_version
    numerical, categorical, indicators, reference = _reference(engine, version, references)
    with engine.connect() as conn:
        population = conn.execute(
            sa.select(monitoring_calibration_rows).where(
                monitoring_calibration_rows.c.model_version == version
            )
        ).all()
        windows = conn.execute(
            sa.select(monitoring_calibration_windows)
            .where(monitoring_calibration_windows.c.model_version == version)
            .order_by(monitoring_calibration_windows.c.window_index)
        ).all()
    features = _features(
        population,
        numerical,
        categorical,
        "calibration_missing",
        indicators,
        index=[r.posting_id for r in population],
    )
    if any(
        not isinstance(w.posting_ids, list) or not all(isinstance(p, str) for p in w.posting_ids)
        for w in windows
    ):
        raise InputUnavailable("calibration_invalid")
    if len(windows) != calibration.n_windows or any(
        len(w.posting_ids) != calibration.window_size for w in windows
    ):
        raise InputUnavailable("calibration_incomplete")
    known = set(features.index)
    if any(not set(w.posting_ids) <= known for w in windows):
        raise InputUnavailable("calibration_ids_missing")
    # The flows container draws a window with replacement only when the population is smaller
    # than a window (jerisk.features.digits.calibration_windows), as a production window never
    # holds an entry twice. Otherwise a repeated id is a corrupted window, not a normal one.
    if len(known) >= calibration.window_size and any(
        len(set(w.posting_ids)) != len(w.posting_ids) for w in windows
    ):
        raise InputUnavailable("calibration_invalid")
    return numerical, categorical, reference, features, windows


def _write_threshold(engine, calibration, value, status: str, details: dict) -> None:
    row = {
        "model_version": calibration.model_version,
        "metric": "drift_share",
        "value": value,
        "status": status,
        "alerts": True,  # drift-share study of 2026-12-04: alert strictly above the value
        "q": calibration.q,
        "n_windows": calibration.n_windows,
        "window_size": calibration.window_size,
        "seed": calibration.seed,
        "details": details,
        "created_at": datetime.now(UTC),
    }
    with engine.begin() as conn:
        conn.execute(_insert_ignoring_conflicts(conn, monitoring_thresholds), row)


def threshold_unavailable(engine, calibration, code: str) -> None:
    """Write a version's threshold as ``unavailable`` with the literal ``code``."""
    details = {"evidently_version": EVIDENTLY_VERSION, "reason": code}
    _write_threshold(engine, calibration, None, UNAVAILABLE, details)


def threshold_pass(engine, calibration, references: dict) -> None:
    """Write the drift-share threshold of one version, once, from its calibration windows."""
    try:
        details = {"evidently_version": EVIDENTLY_VERSION, **_reason(calibration)}
        if _status(calibration, CALIBRATION_STATUSES) != "ok":
            _write_threshold(engine, calibration, None, UNAVAILABLE, details)
            return
        numerical, categorical, reference, features, windows = _calibration_inputs(
            engine, calibration, references
        )
    except InputUnavailable as exc:
        logger.warning(
            "version %s: threshold unavailable (%s)", calibration.model_version, exc.code
        )
        threshold_unavailable(engine, calibration, exc.code)
        return
    started = time.monotonic()
    shares = [
        drift_result(features.loc[list(w.posting_ids)], reference, numerical, categorical)["share"]
        for w in windows
    ]
    details |= {"shares": shares, "seconds": round(time.monotonic() - started, 1)}
    _write_threshold(
        engine, calibration, calibrated_threshold(shares, calibration.q), "ok", details
    )


def _pending_thresholds(conn) -> list:
    c, th = monitoring_calibrations, monitoring_thresholds
    written = sa.select(th.c.model_version).where(
        th.c.model_version == c.c.model_version, th.c.metric == "drift_share"
    )
    return conn.execute(sa.select(c).where(~sa.exists(written)).order_by(c.c.model_version)).all()


# Outcomes of one item in a run, written literally here and compared as such.
WRITTEN, FAILED_WRITTEN, LEFT_PENDING = "written", "processing_failed_written", "left_pending"


def _process(item, step, unavailable) -> str:
    """Run ``step(item)`` and return its outcome: ``WRITTEN`` (``unavailable`` rows with a
    bad-input code included), ``FAILED_WRITTEN`` or ``LEFT_PENDING``.

    A transient failure leaves the item pending for the next run. Any other failure is
    permanent: it is logged with its traceback and the item is written once through
    ``unavailable(item, "processing_failed")``, so it is never retried. If writing those rows
    fails too, the item stays pending and the next run tries it again.
    """
    key = tuple(item)[:2]
    try:
        step(item)
        return WRITTEN
    except Exception as exc:
        if is_transient(exc):
            logger.warning("Evidently step for %s failed transiently; retrying next run", key)
            return LEFT_PENDING
        logger.exception("Evidently step for %s failed permanently; written unavailable", key)
    try:
        unavailable(item, PROCESSING_FAILED)
        return FAILED_WRITTEN
    except Exception as exc:
        # Writing the unavailable rows failed too: the item stays pending and is retried.
        if is_transient(exc):
            logger.warning("could not write %s as unavailable; retrying next run", key)
        else:
            logger.exception("could not write %s as unavailable; retrying next run", key)
        return LEFT_PENDING


def run_once(engine) -> tuple[int, int, int]:
    """Process every pending pass, then every pending calibration.

    Returns ``(drift passes, classification passes, thresholds)`` written, ``unavailable`` rows
    included. Only a transient failure (``is_transient``), or a failure writing the
    ``unavailable`` rows themselves, leaves an item pending for the next run; every other
    permanent failure is written as ``unavailable`` once (see ``_process``) and the loop moves
    on to the next item. A run that wrote any ``processing_failed`` row (an error in this code
    or in Evidently, not bad input) ends with one ERROR summary; the loop itself never stops.
    """
    references: dict = {}
    done = [0, 0, 0]
    failed = 0
    with engine.connect() as conn:
        drift_pending = _pending(conn, DATA_PASS, DRIFT)
        classification_pending = _pending(conn, PERFORMANCE_PASS, CLASSIFICATION)
        threshold_pending = _pending_thresholds(conn)
    steps = (
        (
            drift_pending,
            lambda p: drift_pass(engine, p, references),
            lambda p, code: drift_unavailable(engine, p, code),
        ),
        (
            classification_pending,
            lambda p: classification_pass(engine, p),
            lambda p, code: classification_unavailable(engine, p, code),
        ),
        (
            threshold_pending,
            lambda c: threshold_pass(engine, c, references),
            lambda c, code: threshold_unavailable(engine, c, code),
        ),
    )
    for i, (pending, step, unavailable) in enumerate(steps):
        for item in pending:
            outcome = _process(item, step, unavailable)
            if outcome != LEFT_PENDING:
                done[i] += 1
            if outcome == FAILED_WRITTEN:
                failed += 1
    if failed:
        logger.error(
            "run summary: %d item(s) written as processing_failed; see the tracebacks above",
            failed,
        )
    return done[0], done[1], done[2]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    interval = int(os.environ.get("MONITORING_INTERVAL_SEC", str(DEFAULT_INTERVAL_SEC)))
    engine = sa.create_engine(os.environ["JERISK_DATABASE_URL"], pool_pre_ping=True)
    logger.info("monitoring with evidently %s every %d s", EVIDENTLY_VERSION, interval)
    while True:
        drift, classification, thresholds = run_once(engine)
        logger.info(
            "wrote %d drift pass(es), %d classification pass(es), %d threshold(s)",
            drift,
            classification,
            thresholds,
        )
        time.sleep(interval)


if __name__ == "__main__":
    main()
