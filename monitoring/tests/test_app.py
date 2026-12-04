"""Evidently side of monitoring (Task 9a), run inside the ``monitoring`` image.

The feature tables in ``fixtures/`` are written by ``tests/fixtures/make_monitoring_fixture.py``
(jerisk side) from the ledger fixture; the root suite checks they are up to date.
"""

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import app
import pandas as pd
import pytest
import sqlalchemy as sa

FIXTURES = Path(__file__).parent / "fixtures"
WINDOW_END = datetime(2026, 12, 4, 10, 5, tzinfo=UTC)
FIXTURE_ROWS = 10


@pytest.fixture(scope="module")
def kinds():
    return json.loads((FIXTURES / "columns.json").read_text())


@pytest.fixture(scope="module")
def frames():
    return {
        name: pd.read_csv(FIXTURES / f"{name}.csv") for name in ("reference", "clean", "injected")
    }


@pytest.fixture
def engine(tmp_path):
    engine = sa.create_engine(f"sqlite:///{tmp_path}/monitoring.db")
    app.metadata.create_all(engine)
    yield engine
    engine.dispose()


def records(frame):
    return json.loads(frame.to_json(orient="records"))


def prepare(engine, kinds, reference, window=None, status="ok", end=WINDOW_END, version="1"):
    """Write what the flows container writes for one data pass."""
    with engine.begin() as conn:
        exists = conn.execute(
            sa.select(app.monitoring_references).where(
                app.monitoring_references.c.model_version == version
            )
        ).first()
        if exists is None:
            conn.execute(
                app.monitoring_references.insert(),
                {
                    "model_version": version,
                    "numerical_columns": kinds["numerical"],
                    "categorical_columns": kinds["categorical"],
                },
            )
            conn.execute(
                app.monitoring_reference_rows.insert(),
                [
                    {"model_version": version, "posting_id": f"r{i}", "features": f}
                    for i, f in enumerate(records(reference))
                ],
            )
        conn.execute(
            app.monitoring_passes.insert(),
            {"window_end": end, "kind": "data", "model_version": version, "status": status},
        )
        if window is not None:
            conn.execute(
                app.monitoring_window_rows.insert(),
                [
                    {"window_end": end, "posting_id": f"w{i}", "score": 0.1, "features": f}
                    for i, f in enumerate(records(window))
                ],
            )


def prepare_performance(engine, scores, labels, status="ok", end=WINDOW_END):
    with engine.begin() as conn:
        conn.execute(
            app.monitoring_passes.insert(),
            {"window_end": end, "kind": "performance", "model_version": "1", "status": status},
        )
        conn.execute(
            app.monitoring_window_rows.insert(),
            [
                {"window_end": end, "posting_id": f"w{i}", "score": s, "features": {}}
                for i, s in enumerate(scores)
            ],
        )
        conn.execute(
            app.monitoring_window_labels.insert(),
            [{"window_end": end, "posting_id": f"w{i}", "label": y} for i, y in enumerate(labels)],
        )


def metrics(engine, kind):
    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(app.monitoring_metrics).where(app.monitoring_metrics.c.kind == kind)
        ).mappings()
        return {r["metric"]: dict(r) for r in rows}


def test_app_does_not_import_jerisk():
    assert "jerisk" not in sys.modules


def test_evidently_smoke(frames, kinds):
    """Pinned-version API check: DataDriftPreset and the classification metrics on 10 rows.

    The 10 current rows are compared with the whole reference table, as a window is.
    """
    rows = frames["clean"].head(FIXTURE_ROWS)
    drift = app.drift_result(rows, frames["reference"], kinds["numerical"], kinds["categorical"])
    assert 0 <= drift["share"] <= 1 and set(drift["columns"]) == set(
        kinds["numerical"] + kinds["categorical"]
    )
    labelled = pd.DataFrame(
        {
            "score": [0.9, 0.8, 0.2, 0.6, 0.1, 0.3, 0.7, 0.4, 0.05, 0.95],
            "label": [1, 1, 0, 0, 0, 1, 1, 0, 0, 1],
        }
    )
    result = app.classification_result(labelled)
    assert result["precision"] == pytest.approx(4 / 5)
    assert result["recall"] == pytest.approx(4 / 5)


def test_clean_window_low_drift(frames, kinds):
    drift = app.drift_result(
        frames["clean"], frames["reference"], kinds["numerical"], kinds["categorical"]
    )
    assert drift["share"] < 0.3


def test_injected_window_high_drift(frames, kinds):
    drift = app.drift_result(
        frames["injected"], frames["reference"], kinds["numerical"], kinds["categorical"]
    )
    assert drift["share"] > 0.3


def test_ok_window_gets_its_drift_share(engine, frames, kinds):
    prepare(engine, kinds, frames["reference"], frames["clean"])
    assert app.run_once(engine) == (1, 0)
    rows = metrics(engine, "drift")
    assert set(rows) == {"drift_share", "drifted_columns"}
    assert rows["drift_share"]["status"] == "ok" and rows["drift_share"]["value"] < 0.3
    details = rows["drift_share"]["details"]
    assert details["model_version"] == "1" and details["evidently_version"] == "0.7.23"
    assert details["n_current"] == len(frames["clean"])
    assert details["n_reference"] == len(frames["reference"])


def test_insufficient_window_gets_no_drift_value(engine, frames, kinds):
    prepare(
        engine, kinds, frames["reference"], frames["injected"].head(40), status="insufficient_data"
    )
    app.run_once(engine)
    rows = metrics(engine, "drift")
    assert {m: (r["value"], r["status"]) for m, r in rows.items()} == {
        "drift_share": (None, "insufficient_data"),
        "drifted_columns": (None, "insufficient_data"),
    }


def test_each_window_is_written_once(engine, frames, kinds):
    prepare(engine, kinds, frames["reference"], frames["clean"])
    app.run_once(engine)
    before = metrics(engine, "drift")
    assert app.run_once(engine) == (0, 0)
    assert metrics(engine, "drift") == before
    # A row already written (by another runner) is never overwritten.
    with engine.begin() as conn:
        conn.execute(
            app.monitoring_metrics.update()
            .values(value=0.5)
            .where(app.monitoring_metrics.c.metric == "drift_share")
        )
        conn.execute(
            app.monitoring_metrics.delete().where(
                app.monitoring_metrics.c.metric == "drifted_columns"
            )
        )
    app.run_once(engine)
    rows = metrics(engine, "drift")
    assert rows["drift_share"]["value"] == 0.5 and "drifted_columns" not in rows


def test_reference_is_read_per_version(engine, frames, kinds):
    prepare(engine, kinds, frames["reference"], frames["clean"])
    prepare(
        engine,
        kinds,
        frames["reference"],
        frames["injected"],
        end=WINDOW_END + timedelta(minutes=5),
        version="2",
    )
    assert app.run_once(engine) == (2, 0)
    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(app.monitoring_metrics.c.value, app.monitoring_metrics.c.details)
            .where(app.monitoring_metrics.c.metric == "drift_share")
            .order_by(app.monitoring_metrics.c.window_end)
        ).all()
    assert [r.details["model_version"] for r in rows] == ["1", "2"]
    assert rows[0].value < 0.3 < rows[1].value


def test_classification_pass(engine):
    scores = [0.9, 0.8, 0.2, 0.6, 0.1, 0.3, 0.7, 0.4, 0.05, 0.95] * 40
    labels = [1, 1, 0, 0, 0, 1, 1, 0, 0, 1] * 40
    prepare_performance(engine, scores, labels)
    assert app.run_once(engine) == (0, 1)
    rows = metrics(engine, "classification")
    assert rows["precision"]["value"] == pytest.approx(0.8) and rows["precision"]["status"] == "ok"
    assert rows["recall"]["value"] == pytest.approx(0.8)
    assert rows["recall"]["details"]["n"] == 400


def test_no_predicted_positive_leaves_precision_undefined(engine):
    prepare_performance(engine, [0.1] * 400, [1, 0] * 200)
    app.run_once(engine)
    rows = metrics(engine, "classification")
    assert rows["precision"]["value"] is None and rows["precision"]["status"] == "ok"
    assert rows["precision"]["details"]["reason"] == "no_predicted_positive"
    assert rows["recall"]["value"] == 0.0


@pytest.mark.parametrize("status", ["single_class", "insufficient_data"])
def test_performance_pass_not_ok_gets_no_values(engine, status):
    prepare_performance(engine, [0.9] * 10, [0] * 10, status=status)
    app.run_once(engine)
    rows = metrics(engine, "classification")
    assert {m: (r["value"], r["status"]) for m, r in rows.items()} == {
        "precision": (None, status),
        "recall": (None, status),
    }
