"""The monitoring flow (jerisk side): close windows, prepare them for Evidently, write metrics.

``monitoring_flow`` runs every 2 minutes (``jerisk.flows_runner``). Each run:

1. lists the closed windows after the last data pass (``tumbling_windows``) and, for each one,
   picks the version that scored most of its entries (ties: the latest version), loads that
   version's model and reference bundle, and writes in one transaction: the version's reference
   table (once per version), the data pass, the window's entries with their score and their
   features as that model sees them, and the ``data`` metrics (``n_entries``, ``digit_mad``);
2. for each data pass whose labels are mature and that has no performance pass yet, joins the
   entries of that data pass with the labels released by then and writes, in one transaction,
   the performance pass, the released labels and the ``performance`` metrics
   (``labelled_entries``, ``label_coverage``, ``topk_hit_rate``).

Every pass is written once: the pass row is inserted first with ``ON CONFLICT DO NOTHING`` and
the rest of its transaction is skipped when it already existed. A pass that is not ready writes
nothing. The performance pass measures the entries of its data pass, so an entry re-scored after
its window was prepared stays in that window.

The ``monitoring`` container (Evidently) reads the passes and writes the ``drift`` and
``classification`` metrics; see ``monitoring/app.py``.

Model code: like the API (``jerisk.api.model_holder``), this process has already imported
``jerisk``, so a loaded version runs this process's feature code; a version whose run's
``code_digest`` tag differs from the running code is refused.
"""

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

import mlflow
import pandas as pd
import sqlalchemy as sa
from prefect import flow
from sqlalchemy.engine import Engine

from jerisk.monitoring import tables as t
from jerisk.monitoring.metrics import (
    DEFAULT_LABEL_DELAY_SEC,
    WINDOW_MINUTES,
    Window,
    WindowData,
    as_json_records,
    compute_data_metrics,
    compute_performance_metrics,
    feature_kinds,
    load_window,
    performance_ready,
    scoring_version,
    to_utc,
    tumbling_windows,
    window_features,
)
from jerisk.registry import (
    PACKAGE_DIR,
    REGISTERED_MODEL,
    ReferenceBundle,
    code_digest,
    load_reference_bundle,
)
from jerisk.training.risk_model import RiskModel

logger = logging.getLogger(__name__)

DATA, PERFORMANCE = "data", "performance"


@dataclass
class MonitoringRun:
    data_passes: list[datetime] = field(default_factory=list)  # window ends written this run
    performance_passes: list[datetime] = field(default_factory=list)


def load_scoring_model(version: str) -> RiskModel:
    """The packaged ``RiskModel`` of ``je-risk`` version ``version``, built from this code."""
    client = mlflow.MlflowClient()
    run_id = client.get_model_version(REGISTERED_MODEL, version).run_id
    tag = client.get_run(run_id).data.tags.get("code_digest")
    running = code_digest(PACKAGE_DIR)
    if tag != running:
        raise RuntimeError(
            f"version {version} was built from other jerisk code (code_digest {tag!r}); "
            f"this process runs {running!r}"
        )
    return mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL}/{version}").unwrap_python_model()


def _label_delay_sec() -> int:
    return int(os.environ.get("LABEL_DELAY_SEC", str(DEFAULT_LABEL_DELAY_SEC)))


def _insert_reference(conn, version: str, bundle: ReferenceBundle, now: datetime) -> None:
    """The version's reference feature table, written once per version."""
    reference = bundle.reference_features
    numerical, categorical = feature_kinds(reference)
    inserted = conn.execute(
        t.insert_ignoring_conflicts(conn, t.monitoring_references).returning(
            t.monitoring_references.c.model_version
        ),
        {
            "model_version": version,
            "numerical_columns": numerical,
            "categorical_columns": categorical,
            "created_at": now,
        },
    ).first()
    if inserted is None:
        return
    rows = [
        {"model_version": version, "posting_id": str(posting_id), "features": features}
        for posting_id, features in zip(reference.index, as_json_records(reference))
    ]
    conn.execute(t.monitoring_reference_rows.insert(), rows)


def _insert_pass(conn, window: Window, kind: str, version: str, status: str, n: int, now) -> bool:
    """Insert the pass row; False when it already existed (the pass is then skipped)."""
    passes = t.monitoring_passes
    inserted = conn.execute(
        t.insert_ignoring_conflicts(conn, passes).returning(passes.c.window_end),
        {
            "window_end": window.end,
            "kind": kind,
            "window_start": window.start,
            "model_version": version,
            "status": status,
            "n_entries": n,
            "prepared_at": now,
        },
    ).first()
    return inserted is not None


def _metric(window: Window, kind: str, metric: str, value, status: str, details: dict) -> dict:
    return {
        "window_end": window.end,
        "kind": kind,
        "metric": metric,
        "value": None if value is None else float(value),
        "status": status,
        "details": details,
    }


def data_pass(
    engine: Engine,
    window: Window,
    now: datetime,
    load_model: Callable[[str], RiskModel],
    load_bundle: Callable[[str], ReferenceBundle],
) -> bool:
    """Prepare ``window`` for Evidently and write its ``data`` metrics, once."""
    with engine.connect() as conn:
        data = load_window(conn, window, now)
    version = scoring_version(data.entries["model_version"])
    bundle, model = load_bundle(version), load_model(version)
    if list(bundle.reference_features.columns) != model.feature_columns:
        raise ValueError(f"version {version}: reference columns differ from the model's")
    metrics = compute_data_metrics(data, bundle)
    features = window_features(data.entries, model)
    scores = data.entries.set_index("posting_id")["score"]
    versions = {str(k): int(v) for k, v in data.entries["model_version"].value_counts().items()}
    details = {"model_version": version, "versions": versions}

    with engine.begin() as conn:
        _insert_reference(conn, version, bundle, now)
        if not _insert_pass(
            conn, window, DATA, version, metrics.drift_status, metrics.n_entries, now
        ):
            return False
        rows = [
            {
                "window_end": window.end,
                "posting_id": str(posting_id),
                "score": float(scores.loc[posting_id]),
                "features": record,
            }
            for posting_id, record in zip(features.index, as_json_records(features))
        ]
        conn.execute(t.monitoring_window_rows.insert(), rows)
        digit = metrics.digit
        conn.execute(
            t.monitoring_metrics.insert(),
            [
                _metric(
                    window, DATA, "n_entries", metrics.n_entries, metrics.drift_status, details
                ),
                _metric(
                    window,
                    DATA,
                    "digit_mad",
                    digit.mad,
                    digit.status,
                    {**details, "n": digit.n, "mad_threshold": bundle.mad_threshold},
                ),
            ],
        )
    return True


def _pending_performance(conn) -> list:
    """Data passes without a performance pass, oldest first."""
    p, q = t.monitoring_passes, t.monitoring_passes.alias("performance")
    done = sa.select(q.c.window_end).where(
        q.c.kind == PERFORMANCE, q.c.window_end == p.c.window_end
    )
    return conn.execute(
        sa.select(p).where(p.c.kind == DATA, ~sa.exists(done)).order_by(p.c.window_end)
    ).all()


def performance_pass(engine: Engine, prepared, now: datetime) -> bool:
    """Write the ``performance`` metrics of a prepared window, once, from its data-pass entries."""
    window = Window(to_utc(prepared.window_start), to_utc(prepared.window_end), prepared.n_entries)
    r, g = t.monitoring_window_rows, t.ground_truth
    released = sa.select(g.c.posting_id, g.c.label).where(g.c.released_at <= now).subquery()
    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(r.c.posting_id, r.c.score, released.c.label)
            .outerjoin(released, released.c.posting_id == r.c.posting_id)
            .where(r.c.window_end == window.end)
            .order_by(r.c.posting_id)
        ).all()
    entries = pd.DataFrame([tuple(x) for x in rows], columns=["posting_id", "score", "label"])
    entries["label"] = entries["label"].astype("Int64")
    m = compute_performance_metrics(WindowData(window, entries))
    status = m.perf_status

    with engine.begin() as conn:
        if not _insert_pass(
            conn, window, PERFORMANCE, prepared.model_version, status, len(entries), now
        ):
            return False
        labelled = entries[entries["label"].notna()]
        if len(labelled):
            conn.execute(
                t.monitoring_window_labels.insert(),
                [
                    {"window_end": window.end, "posting_id": pid, "label": int(label)}
                    for pid, label in zip(labelled["posting_id"], labelled["label"])
                ],
            )
        details = {"model_version": prepared.model_version}
        conn.execute(
            t.monitoring_metrics.insert(),
            [
                _metric(
                    window, PERFORMANCE, "labelled_entries", m.labelled_entries, status, details
                ),
                _metric(window, PERFORMANCE, "label_coverage", m.label_coverage, status, details),
                _metric(
                    window,
                    PERFORMANCE,
                    "topk_hit_rate",
                    m.topk_hit_rate,
                    status,
                    {**details, "k": m.k},
                ),
            ],
        )
    return True


def run_monitoring_once(
    engine: Engine,
    now: datetime | None = None,
    *,
    load_model: Callable[[str], RiskModel] = load_scoring_model,
    load_bundle: Callable[[str], ReferenceBundle] = load_reference_bundle,
    size_minutes: int = WINDOW_MINUTES,
    label_delay_sec: int | None = None,
) -> MonitoringRun:
    """One monitoring pass over the database at ``engine`` (see the module docstring)."""
    now = datetime.now(UTC) if now is None else to_utc(now)
    delay = _label_delay_sec() if label_delay_sec is None else label_delay_sec
    models: dict[str, RiskModel] = {}
    bundles: dict[str, ReferenceBundle] = {}

    def model_of(version: str) -> RiskModel:
        if version not in models:
            models[version] = load_model(version)
        return models[version]

    def bundle_of(version: str) -> ReferenceBundle:
        if version not in bundles:
            bundles[version] = load_bundle(version)
        return bundles[version]

    result = MonitoringRun()
    with engine.connect() as conn:
        last = conn.execute(
            sa.select(sa.func.max(t.monitoring_passes.c.window_end)).where(
                t.monitoring_passes.c.kind == DATA
            )
        ).scalar()
        since = None if last is None else to_utc(last)
        windows = tumbling_windows(conn, size_minutes, now, since)
    for window in windows:
        if data_pass(engine, window, now, model_of, bundle_of):
            result.data_passes.append(window.end)

    with engine.connect() as conn:
        pending = _pending_performance(conn)
    for prepared in pending:
        window = Window(
            to_utc(prepared.window_start), to_utc(prepared.window_end), prepared.n_entries
        )
        if performance_ready(window, now, delay) and performance_pass(engine, prepared, now):
            result.performance_passes.append(window.end)
    logger.info(
        "monitoring: %d data pass(es), %d performance pass(es)",
        len(result.data_passes),
        len(result.performance_passes),
    )
    return result


@flow(name="monitoring_flow")
def monitoring_flow() -> MonitoringRun:
    """One monitoring run against ``JERISK_DATABASE_URL`` and the MLflow registry."""
    engine = sa.create_engine(os.environ["JERISK_DATABASE_URL"], pool_pre_ping=True)
    try:
        return run_monitoring_once(engine)
    finally:
        engine.dispose()
