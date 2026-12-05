"""Tables the monitoring flow reads and writes.

They are created by ``db/init.sql`` in Compose and CI; ``metadata`` mirrors them so unit tests
can create them on SQLite with ``create_schema`` (with the API tables of ``jerisk.api.db``).

Prepared data, read by the ``monitoring`` container (Evidently, pandas 2, no ``jerisk``):

- ``monitoring_references``: one row per model version, with the column kinds Evidently needs
  and the declared 0/1 indicator columns;
  ``monitoring_reference_rows``: that version's 2023 reference feature table, one row per entry.
- ``monitoring_passes``: one row per ``(window_end, kind)`` pass, ``kind`` in ``data`` or
  ``performance``, written once; ``status`` is the window's drift or performance status, or
  ``unavailable`` with a literal ``details.reason`` when it could not be computed for good.
- ``monitoring_calibrations`` / ``_calibration_rows`` / ``_calibration_windows``: per version,
  the normal windows the drift-share threshold is calibrated on; ``monitoring_thresholds``
  holds that threshold, written by the monitoring container.
- ``monitoring_window_rows``: the window's entries (latest prediction per ``posting_id`` within
  the window), their score and their features as the scoring model sees them (an empty object
  for an ``insufficient_data`` window), written with the data pass;
  ``monitoring_window_labels``: the labels released by the performance pass.

Written by the retraining rule (``jerisk.monitoring.rules``):

- ``retraining_events``: one row per claimed window (``UNIQUE(window_end)``), ``state``
  ``claimed`` -> ``submitted`` -> ``training`` -> ``trained`` or ``failed``, with literal
  reason codes in ``reasons``, the submission ``attempt`` and its Prefect ``flow_run_id``, and
  ``attempt_started_at`` (when the current attempt began: the claim or its resubmission), and
  ``registering_at`` (when the worker passed its final check before registration);
- ``retraining_decision_errors``: one row per window and literal code
  (``UNIQUE(window_end, code)``) for a decision that failed permanently; a window with such a
  row is skipped by later decisions.

Features are stored as one JSON object per entry: the feature columns depend on the model
version (its account and user vocabularies), so a fixed relational layout cannot hold them, and
one row per entry keeps the labels a plain join on ``(window_end, posting_id)``.
"""

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import Connection, Engine

from jerisk.api import db as api_db

_JSON = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")
_TS = sa.DateTime(timezone=True)

metadata = sa.MetaData()

ground_truth = sa.Table(
    "ground_truth",
    metadata,
    sa.Column("posting_id", sa.Text, primary_key=True),
    sa.Column("label", sa.Integer, nullable=False),
    sa.Column("marking", sa.SmallInteger, nullable=False),
    sa.Column("is_injected", sa.SmallInteger, nullable=False, server_default="0"),
    sa.Column("sent_at", _TS, nullable=False),
    sa.Column("released_at", _TS, nullable=False),
)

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
    sa.Column("indicator_columns", _JSON, nullable=False),  # 0/1 flags, declared by build.py
    sa.Column("created_at", _TS, nullable=False),
)

monitoring_reference_rows = sa.Table(
    "monitoring_reference_rows",
    metadata,
    sa.Column(
        "model_version",
        sa.Text,
        sa.ForeignKey("monitoring_references.model_version"),
        primary_key=True,
    ),
    sa.Column("posting_id", sa.Text, primary_key=True),
    sa.Column("features", _JSON, nullable=False),
)

monitoring_passes = sa.Table(
    "monitoring_passes",
    metadata,
    sa.Column("window_end", _TS, primary_key=True),
    sa.Column("kind", sa.Text, primary_key=True),
    sa.Column("window_start", _TS, nullable=False),
    sa.Column("model_version", sa.Text, nullable=False),
    sa.Column("status", sa.Text, nullable=False),
    sa.Column("n_entries", sa.Integer, nullable=False),
    sa.Column("prepared_at", _TS, nullable=False),
    sa.Column("details", _JSON, nullable=False),
)

monitoring_calibrations = sa.Table(
    "monitoring_calibrations",
    metadata,
    sa.Column(
        "model_version",
        sa.Text,
        sa.ForeignKey("monitoring_references.model_version"),
        primary_key=True,
    ),
    sa.Column("status", sa.Text, nullable=False),
    sa.Column("q", sa.Float, nullable=False),
    sa.Column("n_windows", sa.Integer, nullable=False),
    sa.Column("window_size", sa.Integer, nullable=False),
    sa.Column("seed", sa.Integer, nullable=False),
    sa.Column("n_population", sa.Integer, nullable=False),
    sa.Column("details", _JSON, nullable=False),
    sa.Column("created_at", _TS, nullable=False),
)

monitoring_calibration_rows = sa.Table(
    "monitoring_calibration_rows",
    metadata,
    sa.Column(
        "model_version",
        sa.Text,
        sa.ForeignKey("monitoring_calibrations.model_version"),
        primary_key=True,
    ),
    sa.Column("posting_id", sa.Text, primary_key=True),
    sa.Column("features", _JSON, nullable=False),
)

monitoring_calibration_windows = sa.Table(
    "monitoring_calibration_windows",
    metadata,
    sa.Column(
        "model_version",
        sa.Text,
        sa.ForeignKey("monitoring_calibrations.model_version"),
        primary_key=True,
    ),
    sa.Column("window_index", sa.Integer, primary_key=True),
    sa.Column("posting_ids", _JSON, nullable=False),
)

monitoring_thresholds = sa.Table(
    "monitoring_thresholds",
    metadata,
    sa.Column(
        "model_version",
        sa.Text,
        sa.ForeignKey("monitoring_calibrations.model_version"),
        primary_key=True,
    ),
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

retraining_events = sa.Table(
    "retraining_events",
    metadata,
    sa.Column(
        "id",
        sa.BigInteger().with_variant(sa.Integer(), "sqlite"),  # SQLite autoincrements INTEGER
        sa.Identity(always=True),
        primary_key=True,
    ),
    sa.Column("window_end", _TS, nullable=False, unique=True),
    sa.Column("state", sa.Text, nullable=False),
    sa.Column("claimed_at", _TS, nullable=False),
    sa.Column("finished_at", _TS),
    sa.Column("reasons", _JSON, nullable=False),
    sa.Column("run_id", sa.Text),
    sa.Column("new_version", sa.Text),
    sa.Column("promoted", sa.Boolean),
    sa.Column("attempt", sa.SmallInteger, nullable=False, server_default="1"),
    sa.Column("flow_run_id", sa.Text),
    sa.Column("submitted_at", _TS),
    sa.Column("started_at", _TS),
    sa.Column("attempt_started_at", _TS),
    sa.Column("registering_at", _TS),
    sa.Column("state_read_error", sa.Text),
    sa.CheckConstraint(
        "state IN ('claimed', 'submitted', 'training', 'trained', 'failed')",
        name="retraining_state",
    ),
)

retraining_decision_errors = sa.Table(
    "retraining_decision_errors",
    metadata,
    sa.Column(
        "id",
        sa.BigInteger().with_variant(sa.Integer(), "sqlite"),
        sa.Identity(always=True),
        primary_key=True,
    ),
    sa.Column("occurred_at", _TS, nullable=False),
    sa.Column("window_end", _TS),
    sa.Column("code", sa.Text, nullable=False),
    sa.Column("details", _JSON, nullable=False),
    sa.Index("retraining_decision_errors_window_code", "window_end", "code", unique=True),
)


def create_schema(engine: Engine) -> None:
    """Create the API and monitoring tables (unit tests; Compose and CI use ``db/init.sql``)."""
    api_db.create_schema(engine)
    metadata.create_all(engine)


def insert_ignoring_conflicts(conn: Connection, table: sa.Table):
    """``INSERT ... ON CONFLICT DO NOTHING`` on the table's primary key (Postgres or SQLite)."""
    dialects = {"postgresql": postgresql, "sqlite": sqlite}
    if conn.dialect.name not in dialects:
        raise ValueError(f"unsupported database dialect {conn.dialect.name!r}")
    keys = [column.name for column in table.primary_key.columns]
    return dialects[conn.dialect.name].insert(table).on_conflict_do_nothing(index_elements=keys)
