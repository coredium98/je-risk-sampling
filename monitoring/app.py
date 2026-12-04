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
  ``score >= 0.5``) and writes ``precision`` and ``recall``.

Each row's ``status`` is the pass's status, copied: a pass that is not ``ok`` (for example an
``insufficient_data`` window) gets its rows with a null value and Evidently is not run. Each
``(window_end, kind)`` is written once (``ON CONFLICT DO NOTHING``, one transaction). When no
entry is predicted positive, precision is undefined: its value is null and ``details.reason``
is ``no_predicted_positive`` (scikit-learn would otherwise report 0 with a warning).

Docs read for this version: https://docs.evidentlyai.com/metrics/preset_data_drift,
https://docs.evidentlyai.com/metrics/customize_data_drift,
https://docs.evidentlyai.com/docs/library/data_definition,
https://docs.evidentlyai.com/docs/library/output_formats,
https://docs.evidentlyai.com/metrics/all_metrics.
"""

import logging
import os
import time
from importlib.metadata import version

import pandas as pd
import sqlalchemy as sa
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.metrics import Precision, Recall
from evidently.presets import DataDriftPreset
from sqlalchemy.dialects import postgresql, sqlite

logger = logging.getLogger("monitoring")

DRIFT, CLASSIFICATION = "drift", "classification"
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
    sa.Column("status", sa.Text, nullable=False),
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
    snapshot = Report([DataDriftPreset()]).run(
        Dataset.from_pandas(current[columns].reset_index(drop=True), data_definition=definition),
        Dataset.from_pandas(reference[columns].reset_index(drop=True), data_definition=definition),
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


def _insert_ignoring_conflicts(conn):
    dialects = {"postgresql": postgresql, "sqlite": sqlite}
    if conn.dialect.name not in dialects:
        raise ValueError(f"unsupported database dialect {conn.dialect.name!r}")
    return (
        dialects[conn.dialect.name]
        .insert(monitoring_metrics)
        .on_conflict_do_nothing(index_elements=["window_end", "kind", "metric"])
    )


def _pending(conn, pass_kind: str, metric_kind: str) -> list:
    """Passes of ``pass_kind`` that have no ``metric_kind`` row yet, oldest first."""
    p, m = monitoring_passes, monitoring_metrics
    written = sa.select(m.c.window_end).where(
        m.c.kind == metric_kind, m.c.window_end == p.c.window_end
    )
    return conn.execute(
        sa.select(p).where(p.c.kind == pass_kind, ~sa.exists(written)).order_by(p.c.window_end)
    ).all()


def _features(rows, columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame([row.features for row in rows], columns=columns)


def _write(engine, prepared, kind: str, values: dict) -> None:
    rows = [
        {
            "window_end": prepared.window_end,
            "kind": kind,
            "metric": metric,
            "value": value,
            "status": prepared.status,
            "details": metric_details,
        }
        for metric, (value, metric_details) in values.items()
    ]
    with engine.begin() as conn:
        conn.execute(_insert_ignoring_conflicts(conn), rows)


def drift_pass(engine, prepared, references: dict) -> None:
    """Write the ``drift`` rows of one data pass."""
    details = {"model_version": prepared.model_version, "evidently_version": EVIDENTLY_VERSION}
    if prepared.status != "ok":
        _write(
            engine,
            prepared,
            DRIFT,
            {"drift_share": (None, details), "drifted_columns": (None, details)},
        )
        return
    version = prepared.model_version
    with engine.connect() as conn:
        if version not in references:
            ref = conn.execute(
                sa.select(monitoring_references).where(
                    monitoring_references.c.model_version == version
                )
            ).one()
            numerical, categorical = list(ref.numerical_columns), list(ref.categorical_columns)
            rows = conn.execute(
                sa.select(monitoring_reference_rows.c.features).where(
                    monitoring_reference_rows.c.model_version == version
                )
            ).all()
            references[version] = (numerical, categorical, _features(rows, numerical + categorical))
        numerical, categorical, reference = references[version]
        rows = conn.execute(
            sa.select(monitoring_window_rows.c.features).where(
                monitoring_window_rows.c.window_end == prepared.window_end
            )
        ).all()
    current = _features(rows, numerical + categorical)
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


def classification_pass(engine, prepared) -> None:
    """Write the ``classification`` rows of one performance pass."""
    details = {
        "model_version": prepared.model_version,
        "evidently_version": EVIDENTLY_VERSION,
        "prediction_threshold": PREDICTION_THRESHOLD,
    }
    if prepared.status != "ok":
        _write(
            engine,
            prepared,
            CLASSIFICATION,
            {"precision": (None, details), "recall": (None, details)},
        )
        return
    r, lab = monitoring_window_rows, monitoring_window_labels
    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(r.c.score, lab.c.label)
            .join(lab, (lab.c.window_end == r.c.window_end) & (lab.c.posting_id == r.c.posting_id))
            .where(r.c.window_end == prepared.window_end)
        ).all()
    result = classification_result(pd.DataFrame(rows, columns=["score", "label"]))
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


def run_once(engine) -> tuple[int, int]:
    """Process every pending pass; return ``(drift passes, classification passes)`` written.

    A window whose computation fails is logged and left pending, so the next run retries it.
    """
    references: dict = {}
    done = [0, 0]
    with engine.connect() as conn:
        drift_pending = _pending(conn, DATA_PASS, DRIFT)
        classification_pending = _pending(conn, PERFORMANCE_PASS, CLASSIFICATION)
    for i, (pending, step) in enumerate(
        (
            (drift_pending, lambda p: drift_pass(engine, p, references)),
            (classification_pending, lambda p: classification_pass(engine, p)),
        )
    ):
        for prepared in pending:
            try:
                step(prepared)
                done[i] += 1
            except Exception:
                logger.exception(
                    "window %s: Evidently pass failed; retrying next run", prepared.window_end
                )
    return done[0], done[1]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    interval = int(os.environ.get("MONITORING_INTERVAL_SEC", str(DEFAULT_INTERVAL_SEC)))
    engine = sa.create_engine(os.environ["JERISK_DATABASE_URL"], pool_pre_ping=True)
    logger.info("monitoring with evidently %s every %d s", EVIDENTLY_VERSION, interval)
    while True:
        drift, classification = run_once(engine)
        logger.info("wrote %d drift and %d classification pass(es)", drift, classification)
        time.sleep(interval)


if __name__ == "__main__":
    main()
