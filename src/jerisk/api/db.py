"""Storage of scored entries and predictions.

The tables are created by ``db/init.sql`` in Compose and CI; ``metadata`` mirrors the two the
API writes, so unit tests can create them on SQLite with ``create_schema``.

``scored_entries`` keeps the first raw entry stored under a ``posting_id`` (``header`` holds the
entry-level fields, ``lines`` the line-level ones: together exactly ``TRAINING_COLUMNS``).
Every scoring adds a ``predictions`` row; monitoring reads the latest one per ``posting_id``.
The entry and its prediction are written in one transaction.
"""

from datetime import UTC, datetime

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import Engine

_JSON = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")

metadata = sa.MetaData()

scored_entries = sa.Table(
    "scored_entries",
    metadata,
    sa.Column("posting_id", sa.Text, primary_key=True),
    sa.Column("header", _JSON, nullable=False),
    sa.Column("lines", _JSON, nullable=False),
    sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
)

predictions = sa.Table(
    "predictions",
    metadata,
    sa.Column("id", sa.BigInteger().with_variant(sa.Integer, "sqlite"), primary_key=True),
    sa.Column(
        "posting_id",
        sa.Text,
        sa.ForeignKey("scored_entries.posting_id"),
        nullable=False,
        index=True,
    ),
    sa.Column("scored_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("model_version", sa.Text, nullable=False),
    sa.Column("score", sa.Float, nullable=False),
    sa.Column("latency_ms", sa.Float, nullable=False),
)


def create_engine(url: str) -> Engine:
    return sa.create_engine(url, pool_pre_ping=True)


def create_schema(engine: Engine) -> None:
    """Create the API tables (unit tests; Compose and CI use ``db/init.sql``)."""
    metadata.create_all(engine)


def _insert_entry_if_new(engine: Engine):
    dialects = {"postgresql": postgresql, "sqlite": sqlite}
    if engine.dialect.name not in dialects:
        raise ValueError(f"unsupported database dialect {engine.dialect.name!r}")
    return (
        dialects[engine.dialect.name]
        .insert(scored_entries)
        .on_conflict_do_nothing(index_elements=["posting_id"])
    )


def store_scoring(
    engine: Engine,
    posting_id: str,
    header: dict,
    lines: list[dict],
    model_version: str,
    score: float,
    latency_ms: float,
) -> None:
    """Store the entry (kept if already present) and add its prediction, in one transaction."""
    now = datetime.now(UTC)
    with engine.begin() as conn:
        conn.execute(
            _insert_entry_if_new(engine),
            {"posting_id": posting_id, "header": header, "lines": lines, "received_at": now},
        )
        conn.execute(
            predictions.insert(),
            {
                "posting_id": posting_id,
                "scored_at": now,
                "model_version": model_version,
                "score": score,
                "latency_ms": latency_ms,
            },
        )
