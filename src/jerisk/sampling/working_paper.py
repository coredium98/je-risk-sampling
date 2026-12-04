"""Build-a-sample mode: the K riskiest journal entries of a period, as a reproducible working paper.

``build_sample`` takes the population, the unique ``posting_id`` values in ``scored_entries``
whose ``posting_date`` falls in the period (both ends included), and re-scores all of it with
the holder's current ``(model, version, run_id)``, read once: a paper never mixes versions and
never reuses earlier predictions. Its re-scores are not written to ``predictions``, so
monitoring never sees them; they live only in the paper's snapshot.

The snapshot covers everything the paper shows (decision of 2026-12-04). It is the canonical
JSON (sorted keys, no spaces, ASCII) of ``{"id", "created_at"`` (UTC, microseconds),
``"entries": [[posting_id, score], ...]`` (the whole population, sorted by posting_id),
``"selected": [[posting_id, score, reasons], ...]`` (rank order), ``"k"``, ``"model_version"``,
``"run_id"``, ``"period_start"``, ``"period_end"}``. The row is inserted first, so that its id
is known, and its snapshot and hash are written in the same transaction.
Scores are written with Python's shortest round-trip float representation, so reading them back
gives the identical floats. ``data_hash`` is the SHA-256 of the snapshot bytes. The selection
ranks by score descending, ties by ``posting_id`` ascending, and keeps the first K (all of the
population when K is larger).

Each selected entry carries reasons: the rule flags that apply to it, computed with the Task 2
feature definitions (``jerisk.features.build``) and the reference statistics of the paper's own
model version. They are in the snapshot and also stored with the selection
(``working_papers.selected``).

``regenerate`` rebuilds a paper from its stored row only (no model, no ``scored_entries``, no
feature computation) and checks it: the hash, then every stored column the paper shows (K,
version, run ID, period) and the stored selection (ranks, ids, scores, reasons) against the
snapshot, and the snapshot's selection against the ranking of its population. Any difference
raises ``SnapshotMismatch``, and so does a stored value of the wrong type or shape.

Trust boundary: the snapshot and its hash live in the same row. A change to any value the paper
shows is detected, but a wholesale replacement of the row (a new snapshot with its own new
hash) can only be detected against an independently kept copy of the data hash, such as the
downloaded paper.
"""

import hashlib
import json
import math
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal

import pandas as pd
import sqlalchemy as sa

from jerisk.api import db
from jerisk.api.model_holder import ModelHolder
from jerisk.api.schemas import MAX_SAMPLE_K
from jerisk.evaluation.topk import production_k
from jerisk.features.build import ReferenceStats, build_entry_features, main_accounts
from jerisk.training.risk_model import coerce_lines

# ReferenceStats quantiles are a 101-point grid (0.00, 0.01, ..., 1.00): index 99 is the 0.99
# quantile of entry amounts, so an amount above it is in the top 1%.
TOP_1PCT_INDEX = 99


class EmptyPopulation(Exception):
    """No stored journal entry is posted in the period: there is nothing to sample."""


class ModelNotReady(Exception):
    """The holder serves no model yet."""


class ModelNotReadyForSampling(ModelNotReady):
    """The served model carries no reference statistics, so its sample cannot be explained."""


class SnapshotMismatch(Exception):
    """A stored paper whose snapshot no longer agrees with its hash or its stored columns."""


class PaperNotFound(LookupError):
    """No working paper with this id."""


@dataclass(frozen=True)
class SelectedEntry:
    rank: int
    posting_id: str
    score: float
    reasons: tuple[dict, ...]  # {"code", "text"}: the rule flags observed on the entry


@dataclass(frozen=True)
class WorkingPaper:
    id: int
    created_at: datetime  # UTC, microsecond precision
    period_start: date
    period_end: date
    k: int
    model_version: str
    run_id: str
    data_hash: str
    population_ids: tuple[str, ...]  # sorted
    selected: tuple[SelectedEntry, ...]  # in rank order

    @property
    def selected_ids(self) -> tuple[str, ...]:
        return tuple(entry.posting_id for entry in self.selected)

    @property
    def selected_scores(self) -> tuple[float, ...]:
        return tuple(entry.score for entry in self.selected)

    def to_dict(self) -> dict:
        """The paper as the API answers it."""
        return {
            "id": self.id,
            "created_at": _timestamp(self.created_at),
            "period_start": self.period_start.isoformat(),
            "period_end": self.period_end.isoformat(),
            "k": self.k,
            "population": len(self.population_ids),
            "model_version": self.model_version,
            "run_id": self.run_id,
            "data_hash": self.data_hash,
            "selected": [_selected_record(entry) for entry in self.selected],
        }

    def to_markdown(self) -> str:
        """The working paper as Markdown; the same stored paper always gives the same text."""
        period = f"{_cell(self.period_start.isoformat())} to {_cell(self.period_end.isoformat())}"
        method = (
            "Population: every distinct journal entry stored by this system when the sample was "
            "built (entries received through its scoring API) whose posting date falls in the "
            "period, both dates included. It is not necessarily the complete general ledger. "
            f"Each of them was scored with model version {self.model_version}. "
            "The entries are ranked by score, highest first, ties by posting ID; the first K are "
            "selected. A score ranks an entry for review: it is not a finding. The reasons are "
            "the rule flags observed on each entry: entered on a weekend, entered after hours "
            "(before 07:00 or from 19:00), round amount (a multiple of 100), amount in the top "
            "1% of its account in the model's reference period."
        )
        snapshot = (
            "The snapshot (paper ID, creation time, posting IDs and scores of the whole "
            "population, the selected entries with their scores and reasons, K, model version, "
            "run ID and period) is stored with this paper, and the data hash is its SHA-256: a "
            "later change to any of these values is detected when the paper is opened again."
        )
        trust = (
            "The snapshot and its hash are stored in the same database row, so replacing the "
            "whole row with another consistent one can only be detected by comparing with an "
            "independently kept copy of the data hash, such as this downloaded paper."
        )
        lines = [
            f"# Working paper {_cell(self.id)}: risk-based journal entry sample",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| Period (posting date) | {period} |",
            f"| Population | {_cell(len(self.population_ids))} journal entries |",
            f"| Sample size (K) | {_cell(self.k)} (selected: {_cell(len(self.selected))}) |",
            f"| Model | je-risk version {_cell(self.model_version)} |",
            f"| MLflow run ID | {_cell(self.run_id)} |",
            f"| Data hash (SHA-256 of the snapshot) | {_cell(self.data_hash)} |",
            f"| Created (UTC) | {_cell(_timestamp(self.created_at))} |",
            "",
            "## Method",
            "",
            _cell(method),
            "",
            _cell(snapshot),
            "",
            _cell(trust),
            "",
            "## Selected entries",
            "",
            "| Rank | Posting ID | Score | Reasons |",
            "| --- | --- | --- | --- |",
        ]
        for entry in self.selected:
            reasons = "; ".join(reason["text"] for reason in entry.reasons) or "No rule flag"
            lines.append(
                f"| {_cell(entry.rank)} | {_cell(entry.posting_id)} | {_cell(f'{entry.score:.4f}')} | "
                f"{_cell(reasons)} |"
            )
        return "\n".join(lines) + "\n"


# Every value written into the Markdown goes through ``_cell``, numbers included: HTML-significant
# characters become entities and Markdown metacharacters are backslash-escaped, so a
# client-chosen value (a posting ID sent to /score) renders as literal text: no link, image,
# HTML, strikethrough or broken table. ':', '.' and '@' are escaped because GFM turns
# "https://...", "www...." and "a@b.c" into links without any bracket.
_MARKDOWN_ESCAPES = {
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    **{char: "\\" + char for char in "\\`*_[]()#|!:.@~"},
}


def _cell(text: object) -> str:
    """Text rendered literally in Markdown, inside a table cell or a paragraph."""
    return "".join(_MARKDOWN_ESCAPES.get(char, char) for char in visible_text(text))


# One visible representation for text that could otherwise display alike ("JE A" and "JE\nA"),
# shared with the frontend (frontend/display.py, kept identical; a test compares them): a
# backslash is shown as \\, newline, carriage return and tab as \n, \r and \t, and any other
# control, format or line/paragraph separator character as \u{XXXX}.
_VISIBLE_ESCAPES = {"\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}
_HIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp", "Zs"})


def visible_text(value: object) -> str:
    """``value`` as text in which every character is visible and no two values look alike.

    A plain space is kept only between two other characters: leading, trailing and repeated
    spaces collapse when Markdown or HTML is rendered, so they are shown as \\u{0020}, like
    every other space separator (no-break space, en space…).
    """
    text = str(value)
    out = []
    for i, char in enumerate(text):
        if char in _VISIBLE_ESCAPES:
            out.append(_VISIBLE_ESCAPES[char])
        elif char == " " and 0 < i < len(text) - 1 and text[i - 1] != " " and text[i + 1] != " ":
            out.append(char)
        elif char == " " or unicodedata.category(char) in _HIDDEN_CATEGORIES:
            out.append(f"\\u{{{ord(char):04X}}}")
        else:
            out.append(char)
    return "".join(out)


def _timestamp(moment: datetime) -> str:
    """UTC with microseconds: the fixed precision of ``created_at`` in the snapshot."""
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _selected_record(entry: SelectedEntry) -> dict:
    return {
        "rank": entry.rank,
        "posting_id": entry.posting_id,
        "score": entry.score,
        "reasons": [dict(reason) for reason in entry.reasons],
    }


def rank_entries(scores: dict[str, float]) -> list[tuple[str, float]]:
    """``(posting_id, score)`` by score descending, ties by ``posting_id`` ascending."""
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def snapshot_bytes(
    paper_id: int,
    created_at: datetime,
    scores: dict[str, float],
    selected: list[tuple[str, float, list[dict]]],
    model_version: str,
    run_id: str,
    k: int,
    period_start: date,
    period_end: date,
) -> bytes:
    """The canonical snapshot of a paper; ``selected`` is ``(posting_id, score, reasons)``."""
    payload = {
        "id": paper_id,
        "created_at": _timestamp(created_at),
        "entries": [[posting_id, scores[posting_id]] for posting_id in sorted(scores)],
        "selected": [[pid, score, [dict(r) for r in reasons]] for pid, score, reasons in selected],
        "k": k,
        "model_version": model_version,
        "run_id": run_id,
        "period_start": period_start.isoformat(),
        "period_end": period_end.isoformat(),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "ascii"
    )


def entry_reasons(lines: pd.DataFrame, reference: ReferenceStats) -> dict[str, list[dict]]:
    """The rule flags of each entry of ``lines``, as ``{"code", "text"}`` reasons.

    Weekend, after hours and round amount are the Task 2 features ``is_weekend``,
    ``is_after_hours`` and ``is_round_100``. The top 1% compares the entry amount (its debit
    total, ``amount_total``) with the 0.99 quantile of its main account (largest debit line) in
    ``reference``, or of all accounts pooled when the account is not in the reference, as the
    ``amount_pct_in_account`` feature does.
    """
    coerced = coerce_lines(lines)
    features = build_entry_features(coerced, reference, {"R", "T"})
    main = main_accounts(coerced).reindex(features.index)
    out: dict[str, list[dict]] = {}
    for posting_id, row in features.iterrows():
        reasons = []
        if row["is_weekend"]:
            reasons.append({"code": "weekend", "text": "Entered on a weekend"})
        if row["is_after_hours"]:
            reasons.append(
                {"code": "after_hours", "text": "Entered after hours (before 07:00 or from 19:00)"}
            )
        if row["is_round_100"]:
            reasons.append({"code": "round_amount", "text": "Round amount (a multiple of 100)"})
        account = int(main[posting_id])
        if account in reference.account_quantiles:
            threshold = reference.account_quantiles[account][TOP_1PCT_INDEX]
            text = f"Amount in the top 1% of account {account} in the model's reference period"
        else:
            threshold = reference.pooled_quantiles[TOP_1PCT_INDEX]
            text = (
                f"Amount in the top 1% of all accounts in the model's reference period "
                f"(account {account} is not in it)"
            )
        if row["amount_total"] > threshold:
            reasons.append({"code": "account_top_1pct", "text": text})
        out[str(posting_id)] = reasons
    return out


@contextmanager
def _transaction(conn: sa.Engine | sa.Connection) -> Iterator[sa.Connection]:
    """A transaction on an engine, or the caller's connection as it is."""
    if isinstance(conn, sa.Engine):
        with conn.begin() as connection:
            yield connection
    else:
        yield conn


def _check_k(k) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_SAMPLE_K:
        raise ValueError(f"k must be an integer from 1 to {MAX_SAMPLE_K}, got {k!r}")


def _reference(model) -> ReferenceStats:
    python_model = model.unwrap_python_model() if hasattr(model, "unwrap_python_model") else model
    reference = getattr(python_model, "reference", None)
    if not isinstance(reference, ReferenceStats):
        raise ModelNotReadyForSampling(
            "the served model carries no reference statistics to explain its sample"
        )
    return reference


def build_sample(
    period_start: date,
    period_end: date,
    k: int | None,
    conn: sa.Engine | sa.Connection,
    holder: ModelHolder,
) -> WorkingPaper:
    """Re-score the period under the holder's current version, select K, store the paper.

    ``k`` None means ``production_k`` of the population (1%, at least one). Raises
    ``ModelNotReady`` when the holder serves no model and ``EmptyPopulation`` (nothing stored)
    when no entry is posted in the period.
    """
    if period_start > period_end:
        raise ValueError(f"period_start {period_start} is after period_end {period_end}")
    if k is not None:
        _check_k(k)
    served = holder.current()  # read once: one (model, version, run_id) for the whole paper
    if served is None:
        raise ModelNotReady("no model is served yet")
    reference = _reference(served.model)  # before the period is read: fail fast
    posting_date = db.scored_entries.c.header["posting_date"].as_string()
    with _transaction(conn) as connection:
        rows = connection.execute(
            sa.select(
                db.scored_entries.c.posting_id,
                db.scored_entries.c.header,
                db.scored_entries.c.lines,
            )
            .where(posting_date.between(period_start.isoformat(), period_end.isoformat()))
            .order_by(db.scored_entries.c.posting_id)
        ).all()
    if not rows:
        raise EmptyPopulation(
            f"no journal entry is posted from {period_start.isoformat()} to "
            f"{period_end.isoformat()}"
        )
    frame = db.entries_lines((row.header, row.lines) for row in rows)
    out = served.model.predict(frame)
    scores = {
        str(pid): float(score) for pid, score in zip(out["posting_id"], out["score"], strict=True)
    }
    population = sorted(str(row.posting_id) for row in rows)
    if sorted(scores) != population:
        raise RuntimeError("the model did not score exactly the period's entries")
    if not all(math.isfinite(s) and 0.0 <= s <= 1.0 for s in scores.values()):
        raise RuntimeError("the model gave a score outside [0, 1]")
    if k is None:
        k = production_k(len(population))
    ranked = rank_entries(scores)[:k]
    chosen = frame[frame["posting_id"].isin([pid for pid, _ in ranked])]
    reasons = entry_reasons(chosen, reference)
    selected = tuple(
        SelectedEntry(rank, pid, score, tuple(reasons[pid]))
        for rank, (pid, score) in enumerate(ranked, start=1)
    )
    shown = [(e.posting_id, e.score, list(e.reasons)) for e in selected]
    created_at = datetime.now(UTC)
    with _transaction(conn) as connection:
        # Insert first to learn the id, then bind id and creation time into the snapshot.
        paper_id = connection.execute(
            db.working_papers.insert()
            .values(
                created_at=created_at,
                period_start=period_start,
                period_end=period_end,
                k=k,
                model_version=served.version,
                run_id=served.run_id,
                snapshot=b"",
                data_hash="",
                selected=[_selected_record(entry) for entry in selected],
            )
            .returning(db.working_papers.c.id)
        ).scalar_one()
        snapshot = snapshot_bytes(
            paper_id,
            created_at,
            scores,
            shown,
            served.version,
            served.run_id,
            k,
            period_start,
            period_end,
        )
        data_hash = hashlib.sha256(snapshot).hexdigest()
        connection.execute(
            db.working_papers.update()
            .where(db.working_papers.c.id == paper_id)
            .values(snapshot=snapshot, data_hash=data_hash)
        )
    return WorkingPaper(
        id=paper_id,
        created_at=created_at,
        period_start=period_start,
        period_end=period_end,
        k=k,
        model_version=served.version,
        run_id=served.run_id,
        data_hash=data_hash,
        population_ids=tuple(population),
        selected=selected,
    )


def regenerate(paper_id: int, conn: sa.Engine | sa.Connection) -> WorkingPaper:
    """Rebuild a stored paper from its snapshot only (no model, no ``scored_entries``).

    Raises ``PaperNotFound`` for an unknown id and ``SnapshotMismatch`` when the snapshot no
    longer hashes to ``data_hash``, disagrees with the stored K, version or run ID, or gives
    another selection than the stored one.
    """
    with _transaction(conn) as connection:
        row = connection.execute(
            sa.select(
                db.working_papers,
                sa.cast(db.working_papers.c.selected, sa.Text).label("selected_text"),
            ).where(db.working_papers.c.id == paper_id)
        ).first()
    if row is None:
        raise PaperNotFound(f"no working paper {paper_id}")
    try:
        return _checked_paper(row)
    except SnapshotMismatch:
        raise
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        raise SnapshotMismatch(
            f"working paper {paper_id}: stored values have the wrong type or shape ({exc!r})"
        ) from None


def _exact(value):
    """A JSON value with each number kept exactly and typed: true, 1, 1.0 and 0.1 + 1e-40 all
    differ (a float read would merge them; ``True == 1`` in Python)."""
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, Decimal):
        return ("number", value)  # Decimal equality is exact; normalize() would round
    if isinstance(value, float):  # the expected side: written with repr(), read back exactly
        return ("number", Decimal(repr(value)))
    if isinstance(value, list):
        return ("list", tuple(_exact(item) for item in value))
    if isinstance(value, dict):
        return ("object", tuple(sorted((key, _exact(item)) for key, item in value.items())))
    return (type(value).__name__, value)


def _stored_selection(text: str):
    """The stored ``selected`` JSON with every number read exactly (no float rounding)."""
    return json.loads(text, parse_float=Decimal)


def _checked_paper(row) -> WorkingPaper:
    """The paper of a stored row, after every check; malformed values raise from the parsing."""
    paper_id = row.id
    snapshot = bytes(row.snapshot)
    if hashlib.sha256(snapshot).hexdigest() != row.data_hash:
        raise SnapshotMismatch(f"working paper {paper_id}: the snapshot does not match its hash")
    payload = json.loads(snapshot.decode("ascii"))
    created_at = row.created_at
    if created_at.tzinfo is None:  # SQLite returns naive UTC timestamps
        created_at = created_at.replace(tzinfo=UTC)
    created_at = created_at.astimezone(UTC)
    scores = {pid: score for pid, score in payload["entries"]}
    shown = [(pid, score, reasons) for pid, score, reasons in payload["selected"]]
    # Rebuilding the canonical bytes from the stored columns and the parsed lists must give
    # the stored snapshot exactly: this checks id, creation time, K, version, run ID, period,
    # and that the snapshot holds nothing else and nothing of another type.
    expected = snapshot_bytes(
        row.id,
        created_at,
        scores,
        shown,
        row.model_version,
        row.run_id,
        row.k,
        row.period_start,
        row.period_end,
    )
    if expected != snapshot or len(scores) != len(payload["entries"]):
        raise SnapshotMismatch(f"working paper {paper_id}: snapshot and columns disagree")
    if not all(isinstance(pid, str) for pid in scores) or not all(
        isinstance(score, float) for score in scores.values()
    ):
        raise SnapshotMismatch(f"working paper {paper_id}: malformed population")
    selected = tuple(
        SelectedEntry(rank, pid, score, tuple(dict(r) for r in reasons))
        for rank, (pid, score, reasons) in enumerate(shown, start=1)
    )
    if [(e.posting_id, e.score) for e in selected] != rank_entries(scores)[: row.k]:
        raise SnapshotMismatch(
            f"working paper {paper_id}: the snapshot's selection is not its top K"
        )
    if not all(
        isinstance(r, dict)
        and set(r) == {"code", "text"}
        and all(isinstance(v, str) for v in r.values())
        for e in selected
        for r in e.reasons
    ):
        raise SnapshotMismatch(f"working paper {paper_id}: malformed reasons")
    # Compared from the stored JSON text with exact, typed numbers: a stored rank of `true` or
    # `1.0`, or a score changed below float precision, is not what the snapshot recorded.
    stored = _stored_selection(row.selected_text)
    if _exact(stored) != _exact([_selected_record(e) for e in selected]):
        raise SnapshotMismatch(f"working paper {paper_id}: the stored selection differs")
    return WorkingPaper(
        id=int(row.id),
        created_at=created_at,
        period_start=row.period_start,
        period_end=row.period_end,
        k=int(row.k),
        model_version=row.model_version,
        run_id=row.run_id,
        data_hash=row.data_hash,
        population_ids=tuple(sorted(scores)),
        selected=selected,
    )
