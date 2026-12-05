"""Storage of scored entries and predictions.

The tables are created by ``db/init.sql`` in Compose and CI; ``metadata`` mirrors the tables the
API writes so unit tests can create them on SQLite with ``create_schema``.

``scored_entries`` keeps the first raw entry stored under a ``posting_id`` (``header`` holds the
entry-level fields, ``lines`` the line-level ones: together exactly ``TRAINING_COLUMNS``).
Every scoring adds a ``predictions`` row; monitoring reads the latest one per ``posting_id``.
A ``posting_id`` therefore names one entry only: re-scoring it with the identical entry adds a
prediction, while a different entry under a stored ``posting_id`` raises ``PostingIdConflict``
and writes nothing (its prediction would describe data that is not the stored entry). The
comparison (jsonb equality on Postgres, see ``_same_entry``), the entry and its prediction all
happen in one transaction; on Postgres the stored row is locked (``FOR UPDATE``) and a
concurrent insert of the same key waits for the first transaction, so two concurrent requests
cannot both pass.
"""

import hashlib
import json
from collections.abc import Iterable
from datetime import UTC, datetime

import pandas as pd
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import Engine

from jerisk.data.schema import TRAINING_COLUMNS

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
    sa.Index("predictions_scored_at", "scored_at"),
)

overrules = sa.Table(
    "overrules",
    metadata,
    sa.Column("id", sa.BigInteger().with_variant(sa.Integer, "sqlite"), primary_key=True),
    sa.Column("posting_id", sa.Text, sa.ForeignKey("scored_entries.posting_id"), nullable=False),
    sa.Column(
        "decision",
        sa.Text,
        sa.CheckConstraint("decision IN ('accept', 'overrule')"),
        nullable=False,
    ),
    sa.Column("reason", sa.Text, nullable=False),
    sa.Column(
        "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    ),
)


def store_feedback(engine: Engine, posting_id: str, decision: str, reason: str) -> bool:
    """Append one decision for an existing entry, in one statement."""
    source = sa.select(scored_entries.c.posting_id, sa.literal(decision), sa.literal(reason)).where(
        scored_entries.c.posting_id == posting_id
    )
    insert = overrules.insert().from_select(["posting_id", "decision", "reason"], source)
    with engine.begin() as conn:
        return conn.scalar(insert.returning(overrules.c.id)) is not None


# Build-a-sample working papers (Task 13, ``jerisk.sampling.working_paper``).
working_papers = sa.Table(
    "working_papers",
    metadata,
    sa.Column("id", sa.BigInteger().with_variant(sa.Integer, "sqlite"), primary_key=True),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("period_start", sa.Date, nullable=False),
    sa.Column("period_end", sa.Date, nullable=False),
    sa.Column("k", sa.Integer, nullable=False),
    sa.Column("model_version", sa.Text, nullable=False),
    sa.Column("run_id", sa.Text, nullable=False),
    sa.Column("snapshot", sa.LargeBinary, nullable=False),
    sa.Column("data_hash", sa.Text, nullable=False),
    sa.Column("selected", _JSON, nullable=False),
)


def ledger_lines(header: dict, lines: list[dict]) -> pd.DataFrame:
    """One row per line with exactly ``TRAINING_COLUMNS``, typed as the ledger loader types them."""
    return entries_lines([(header, lines)])


def entries_lines(entries: Iterable[tuple[dict, list[dict]]]) -> pd.DataFrame:
    """``ledger_lines`` of several stored entries ``(header, lines)``, in one frame."""
    df = pd.DataFrame([{**header, **line} for header, lines in entries for line in lines])
    for column in ("posting_date", "document_date", "entered_date"):
        df[column] = pd.to_datetime(df[column], format="ISO8601")
    return df[list(TRAINING_COLUMNS)]


class PostingIdConflict(Exception):
    """A different entry is already stored under this ``posting_id``."""

    def __init__(self, posting_id: str):
        super().__init__(f"a different entry is already stored under posting_id {posting_id!r}")
        self.posting_id = posting_id


def entry_digest(header: dict, lines: list[dict]) -> str:
    """SHA-256 of the canonical JSON of an entry's ``TRAINING_COLUMNS`` header and lines."""
    canonical = json.dumps(
        {"header": header, "lines": lines}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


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


def _same_entry(conn, posting_id: str, header: dict, lines: list[dict]) -> bool:
    """Whether the stored entry equals ``header`` and ``lines``, its row locked for the check.

    On Postgres the comparison is jsonb equality in the database, so both sides go through the
    same jsonb normalization (``-0.0`` equals ``0.0``, ``100.0`` equals ``100``). Elsewhere
    (SQLite in unit tests) both sides are hashed in the same canonical JSON.
    """
    if conn.dialect.name == "postgresql":
        return conn.execute(
            sa.text(
                "SELECT header = CAST(:header AS jsonb) AND lines = CAST(:lines AS jsonb)"
                " FROM scored_entries WHERE posting_id = :posting_id FOR UPDATE"
            ),
            {"posting_id": posting_id, "header": json.dumps(header), "lines": json.dumps(lines)},
        ).scalar_one()
    stored = conn.execute(
        sa.select(scored_entries.c.header, scored_entries.c.lines).where(
            scored_entries.c.posting_id == posting_id
        )
    ).one()
    return entry_digest(stored.header, stored.lines) == entry_digest(header, lines)


def store_scoring(
    engine: Engine,
    posting_id: str,
    header: dict,
    lines: list[dict],
    model_version: str,
    score: float,
    latency_ms: float,
) -> None:
    """Store the entry if new and add its prediction, in one transaction.

    Raises ``PostingIdConflict`` (nothing written) when the stored entry under ``posting_id``
    differs from ``header`` and ``lines``.
    """
    now = datetime.now(UTC)
    with engine.begin() as conn:
        # RETURNING, not rowcount: psycopg reports rowcount -1 for an ignored insert.
        inserted = conn.execute(
            _insert_entry_if_new(engine).returning(scored_entries.c.posting_id),
            {"posting_id": posting_id, "header": header, "lines": lines, "received_at": now},
        ).first()
        if inserted is None and not _same_entry(conn, posting_id, header, lines):
            raise PostingIdConflict(posting_id)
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
