"""Evidently side of monitoring (Task 9a), run inside the ``monitoring`` image.

The feature tables in ``fixtures/`` are written by ``tests/fixtures/make_monitoring_fixture.py``
(jerisk side) from the ledger fixture; the root suite checks they are up to date.
"""

import importlib.util
import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import app
import numpy as np
import pandas as pd
import psycopg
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
    names = ("reference", "clean", "injected", "calibration")
    return {
        name: pd.read_csv(FIXTURES / f"{name}.csv", dtype={"posting_id": str}) for name in names
    }


@pytest.fixture
def engine(tmp_path):
    engine = sa.create_engine(f"sqlite:///{tmp_path}/monitoring.db")
    app.metadata.create_all(engine)
    yield engine
    engine.dispose()


def records(frame):
    return json.loads(frame.to_json(orient="records"))


def prepare(
    engine, kinds, reference, window=None, status="ok", end=WINDOW_END, version="1", details=None
):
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
                    "indicator_columns": kinds["indicator"],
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
            {
                "window_end": end,
                "kind": "data",
                "n_entries": 0 if window is None else len(window),
                "model_version": version,
                "status": status,
                "details": details or {},
            },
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
            {
                "window_end": end,
                "kind": "performance",
                "n_entries": len(scores),
                "model_version": "1",
                "status": status,
            },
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


def test_image_does_not_contain_jerisk():
    assert importlib.util.find_spec("jerisk") is None
    shown = subprocess.run(
        [sys.executable, "-m", "pip", "show", "jerisk"], capture_output=True, text=True, check=False
    )
    assert shown.returncode != 0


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
    assert app.run_once(engine) == (1, 0, 0)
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
    assert app.run_once(engine) == (0, 0, 0)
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
    assert app.run_once(engine) == (2, 0, 0)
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
    assert app.run_once(engine) == (0, 1, 0)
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


def test_unavailable_window_gets_no_drift_value_and_keeps_its_reason(engine, frames, kinds):
    prepare(
        engine,
        kinds,
        frames["reference"],
        status="unavailable",
        details={"reason": "model_missing"},
    )
    assert app.run_once(engine) == (1, 0, 0)
    rows = metrics(engine, "drift")
    assert {m: (r["value"], r["status"]) for m, r in rows.items()} == {
        "drift_share": (None, "unavailable"),
        "drifted_columns": (None, "unavailable"),
    }
    assert rows["drift_share"]["details"]["reason"] == "model_missing"


# --- drift-share threshold calibrated on normal windows --------------------------------------


def prepare_calibration(engine, kinds, frames, windows, status="ok", details=None, version="1"):
    """Write what the flows container writes for a version's calibration."""
    prepare(engine, kinds, frames["reference"], frames["clean"], version=version)
    with engine.begin() as conn:
        conn.execute(
            app.monitoring_calibrations.insert(),
            {
                "model_version": version,
                "status": status,
                "q": 0.99,
                "n_windows": len(windows),
                "window_size": 300,
                "seed": 0,
                "details": details or {},
            },
        )
        if status != "ok":
            return
        population = frames["calibration"]
        conn.execute(
            app.monitoring_calibration_rows.insert(),
            [
                {"model_version": version, "posting_id": str(pid), "features": f}
                for pid, f in zip(
                    population["posting_id"], records(population.drop(columns="posting_id"))
                )
            ],
        )
        conn.execute(
            app.monitoring_calibration_windows.insert(),
            [
                {"model_version": version, "window_index": i, "posting_ids": ids}
                for i, ids in enumerate(windows)
            ],
        )


@pytest.fixture(scope="module")
def calibration_windows():
    return json.loads((FIXTURES / "calibration_windows.json").read_text())


@pytest.fixture(scope="module")
def calibrated(tmp_path_factory, frames, kinds, calibration_windows):
    """One database with the fixture model's 200 calibration windows, thresholds computed."""
    engine = sa.create_engine(f"sqlite:///{tmp_path_factory.mktemp('calibration')}/m.db")
    app.metadata.create_all(engine)
    prepare_calibration(engine, kinds, frames, calibration_windows)
    first = app.run_once(engine)
    yield engine, first
    engine.dispose()


def thresholds(engine):
    with engine.connect() as conn:
        return conn.execute(sa.select(app.monitoring_thresholds)).mappings().all()


def test_threshold_is_the_quantile_of_200_normal_windows(calibrated, calibration_windows):
    engine, first = calibrated
    assert first == (1, 0, 1)
    (row,) = thresholds(engine)
    assert len(calibration_windows) == 200 and {len(w) for w in calibration_windows} == {300}
    assert (row["model_version"], row["metric"], row["status"]) == ("1", "drift_share", "ok")
    assert row["alerts"] is True  # the drift share alerts strictly above its threshold
    assert (row["q"], row["n_windows"], row["window_size"], row["seed"]) == (0.99, 200, 300, 0)
    shares = row["details"]["shares"]
    assert len(shares) == 200
    assert row["value"] == pytest.approx(app.calibrated_threshold(shares, 0.99))
    assert row["value"] == pytest.approx(float(np.quantile(shares, 0.99)))


def test_threshold_is_written_once(calibrated):
    engine, _ = calibrated
    before = thresholds(engine)
    assert app.run_once(engine) == (0, 0, 0)
    assert thresholds(engine) == before


def test_clean_window_below_and_injected_window_above_the_threshold(calibrated, frames, kinds):
    engine, _ = calibrated
    (row,) = thresholds(engine)

    def share(name):
        return app.drift_result(
            frames[name], frames["reference"], kinds["numerical"], kinds["categorical"]
        )["share"]

    assert share("clean") < row["value"] < share("injected")


def test_unavailable_calibration_gets_no_threshold(engine, frames, kinds):
    prepare_calibration(
        engine, kinds, frames, [], status="unavailable", details={"reason": "holdout_mismatch"}
    )
    assert app.run_once(engine) == (1, 0, 1)
    (row,) = thresholds(engine)
    assert (row["value"], row["status"]) == (None, "unavailable")
    assert row["details"]["reason"] == "holdout_mismatch"


# --- PR #20 review: permanent input failures are written once, transient ones retried --------


def pending_drift(engine):
    with engine.connect() as conn:
        return app._pending(conn, app.DATA_PASS, app.DRIFT)


def test_window_missing_a_numerical_feature_is_unavailable_after_one_run(engine, frames, kinds):
    """Codex's probe: an ``ok`` window whose rows lack one numerical feature."""
    prepare(engine, kinds, frames["reference"], frames["clean"].drop(columns=kinds["numerical"][0]))
    assert app.run_once(engine) == (1, 0, 0)
    rows = metrics(engine, "drift")
    assert {m: (r["value"], r["status"]) for m, r in rows.items()} == {
        "drift_share": (None, "unavailable"),
        "drifted_columns": (None, "unavailable"),
    }
    assert rows["drift_share"]["details"]["reason"] == "features_missing"
    assert pending_drift(engine) == []
    assert app.run_once(engine) == (0, 0, 0)


def test_window_without_its_reference_is_unavailable(engine, frames, kinds):
    prepare(engine, kinds, frames["reference"], frames["clean"])
    with engine.begin() as conn:
        conn.execute(app.monitoring_reference_rows.delete())
    app.run_once(engine)
    assert metrics(engine, "drift")["drift_share"]["details"]["reason"] == "reference_missing"


def test_window_with_non_numeric_features_is_unavailable(engine, frames, kinds):
    broken = frames["clean"].astype(object)
    broken.loc[0, kinds["numerical"][0]] = "n/a"
    prepare(engine, kinds, frames["reference"], broken)
    app.run_once(engine)
    assert metrics(engine, "drift")["drift_share"]["details"]["reason"] == "features_invalid"


def test_window_row_whose_features_are_json_null_is_unavailable_after_one_run(
    engine, frames, kinds
):
    """PR #20 re-review: a stored JSON ``null`` is a permanent input error, not a retry."""
    prepare(engine, kinds, frames["reference"], frames["clean"])
    with engine.begin() as conn:
        conn.execute(
            app.monitoring_window_rows.update()
            .where(app.monitoring_window_rows.c.posting_id == "w0")
            .values(features=sa.JSON.NULL)
        )
        stored = conn.execute(
            sa.select(app.monitoring_window_rows.c.features).where(
                app.monitoring_window_rows.c.posting_id == "w0"
            )
        ).scalar_one()
    assert stored is None  # JSON null, not SQL NULL (the column is NOT NULL)
    assert app.run_once(engine) == (1, 0, 0)
    rows = metrics(engine, "drift")
    assert {m: (r["value"], r["status"]) for m, r in rows.items()} == {
        "drift_share": (None, "unavailable"),
        "drifted_columns": (None, "unavailable"),
    }
    assert rows["drift_share"]["details"]["reason"] == "features_invalid"
    assert pending_drift(engine) == []
    assert app.run_once(engine) == (0, 0, 0)


def _set_feature(engine, posting_id: str, column: str, value) -> None:
    rows = app.monitoring_window_rows
    with engine.begin() as conn:
        features = conn.execute(
            sa.select(rows.c.features).where(rows.c.posting_id == posting_id)
        ).scalar_one()
        conn.execute(
            rows.update()
            .where(rows.c.posting_id == posting_id)
            .values(features={**features, column: value})
        )


@pytest.mark.parametrize(
    "value",
    [True, 10**309, "N/A", {"nested": 1}, [1.0], None],
    ids=["boolean", "beyond_float", "text", "object", "list", "null"],
)
def test_numerical_feature_of_the_wrong_type_is_unavailable_after_one_run(
    engine, frames, kinds, value
):
    """PR #20 re-review 3: every value of a numerical column must be a finite JSON number that a
    float can hold; a boolean is not an amount. Permanent: written unavailable, never retried."""
    prepare(engine, kinds, frames["reference"], frames["clean"])
    _set_feature(engine, "w0", kinds["numerical"][0], value)
    assert app.run_once(engine) == (1, 0, 0)
    rows = metrics(engine, "drift")
    assert {m: rows[m]["status"] for m in app.DRIFT_METRICS} == dict.fromkeys(
        app.DRIFT_METRICS, "unavailable"
    )
    assert rows["drift_share"]["details"]["reason"] == "features_invalid"
    assert app.run_once(engine) == (0, 0, 0)


def test_boolean_in_a_categorical_column_is_an_indicator(engine, frames, kinds):
    """A 0/1 indicator stored as a JSON boolean stays valid in an indicator column."""
    prepare(engine, kinds, frames["reference"], frames["clean"])
    column = "is_round_100"
    assert column in kinds["indicator"]
    with engine.begin() as conn:
        current = conn.execute(
            sa.select(app.monitoring_window_rows.c.features).where(
                app.monitoring_window_rows.c.posting_id == "w0"
            )
        ).scalar_one()[column]
    _set_feature(engine, "w0", column, bool(current))
    app.run_once(engine)
    assert metrics(engine, "drift")["drift_share"]["status"] == "ok"


def test_ok_performance_pass_without_labels_is_unavailable(engine):
    with engine.begin() as conn:
        conn.execute(
            app.monitoring_passes.insert(),
            {
                "window_end": WINDOW_END,
                "kind": "performance",
                "n_entries": 0,
                "model_version": "1",
                "status": "ok",
            },
        )
    assert app.run_once(engine) == (0, 1, 0)
    rows = metrics(engine, "classification")
    assert {m: (r["value"], r["status"]) for m, r in rows.items()} == {
        "precision": (None, "unavailable"),
        "recall": (None, "unavailable"),
    }
    assert rows["recall"]["details"]["reason"] == "labels_missing"


def test_calibration_window_of_unknown_entries_is_unavailable(engine, frames, kinds):
    windows = [["not-an-entry"] * 300] * 200
    prepare_calibration(engine, kinds, frames, windows)
    assert app.run_once(engine) == (1, 0, 1)
    (row,) = thresholds(engine)
    assert (row["value"], row["status"]) == (None, "unavailable")
    assert row["details"]["reason"] == "calibration_ids_missing"


def test_incomplete_calibration_is_unavailable(engine, frames, kinds, calibration_windows):
    prepare_calibration(engine, kinds, frames, calibration_windows[:10])
    with engine.begin() as conn:
        conn.execute(app.monitoring_calibrations.update().values(n_windows=200))
    app.run_once(engine)
    (row,) = thresholds(engine)
    assert row["status"] == "unavailable" and row["details"]["reason"] == "calibration_incomplete"


def test_database_failure_is_retried_and_writes_nothing(engine, frames, kinds, monkeypatch):
    prepare(engine, kinds, frames["reference"], frames["clean"])
    real = app.drift_result

    def down(*args, **kwargs):
        raise sa.exc.OperationalError("SELECT 1", {}, ConnectionError("connection refused"))

    monkeypatch.setattr(app, "drift_result", down)
    assert app.run_once(engine) == (0, 0, 0)
    assert metrics(engine, "drift") == {} and len(pending_drift(engine)) == 1
    monkeypatch.setattr(app, "drift_result", real)
    assert app.run_once(engine) == (1, 0, 0)
    assert metrics(engine, "drift")["drift_share"]["status"] == "ok"


# --- PR #20 round 5: only transient failures are retried -------------------------------------


def _operational_error():
    return sa.exc.OperationalError("SELECT 1", {}, ConnectionError("connection refused"))


def _database_error(sqlstate: str, error=sa.exc.OperationalError, **kwargs) -> Exception:
    """A SQLAlchemy error wrapping the psycopg error class of ``sqlstate``, as raised by the
    driver (the class carries the SQLSTATE; no server is needed)."""
    return error("SELECT 1", {}, psycopg.errors.lookup(sqlstate)("server error"), **kwargs)


def _wrapped(outer: Exception, inner: Exception) -> Exception:
    """``outer`` raised while handling ``inner`` (implicit ``__context__``)."""
    try:
        try:
            raise inner
        except type(inner):
            raise outer  # the implicit __context__ is what is tested
    except type(outer) as exc:
        return exc


@pytest.mark.parametrize(
    "exc",
    [
        _operational_error(),
        sa.exc.InterfaceError("SELECT 1", {}, Exception("closed")),
        sa.exc.DisconnectionError("lost"),
        sa.exc.TimeoutError("pool exhausted"),
        ConnectionRefusedError("refused"),
        TimeoutError("timed out"),
        _wrapped(RuntimeError("wrapper"), ConnectionResetError("reset")),
        sa.exc.OperationalError("SELECT 1", {}, psycopg.OperationalError("no server")),
        _database_error("08006"),
        _database_error("53300"),
        _database_error("57P01"),
        _database_error("57P02"),
        _database_error("57P03"),
        _database_error("40001", sa.exc.DBAPIError),
        _database_error("40P01", sa.exc.DBAPIError),
        _database_error("55000", connection_invalidated=True),
    ],
    ids=[
        "operational",
        "interface",
        "disconnection",
        "pool_timeout",
        "refused",
        "timeout",
        "chain",
        "no_sqlstate",
        "08006_connection_failure",
        "53300_too_many_connections",
        "57P01_admin_shutdown",
        "57P02_crash_shutdown",
        "57P03_cannot_connect_now",
        "40001_serialization_failure",
        "40P01_deadlock",
        "connection_invalidated",
    ],
)
def test_unreachable_database_is_transient(exc):
    assert app.is_transient(exc)


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("bad input"),
        ZeroDivisionError("division by zero"),
        sa.exc.IntegrityError("INSERT", {}, Exception("constraint")),
        sa.exc.DataError("INSERT", {}, Exception("NaN in JSONB")),
        _wrapped(RuntimeError("wrapper"), KeyError("column")),
        _database_error("55000"),
        _database_error("58P01"),
        _database_error("42P01", sa.exc.ProgrammingError),
        _database_error("23505", sa.exc.IntegrityError),
    ],
    ids=[
        "value",
        "zero_division",
        "integrity",
        "data",
        "chain",
        "55000_object_not_in_prerequisite_state",
        "58P01_undefined_file",
        "42P01_undefined_table",
        "23505_unique_violation",
    ],
)
def test_other_errors_are_permanent(exc):
    assert not app.is_transient(exc)


def test_transient_failure_keeps_the_window_pending_and_writes_nothing(
    engine, frames, kinds, monkeypatch
):
    prepare(engine, kinds, frames["reference"], frames["clean"])

    def down(*args, **kwargs):
        raise _operational_error()

    monkeypatch.setattr(app, "drift_result", down)
    assert app.run_once(engine) == (0, 0, 0)
    assert app.run_once(engine) == (0, 0, 0)
    assert metrics(engine, "drift") == {} and len(pending_drift(engine)) == 1


def test_permanent_evidently_error_is_unavailable_once_and_does_not_block(
    engine, frames, kinds, monkeypatch
):
    """F4: an Evidently error is written once as processing_failed; the next window (another,
    healthy version) is measured in the same run, and the failed window is not retried."""
    prepare(engine, kinds, frames["reference"], frames["clean"])
    later = WINDOW_END + timedelta(minutes=5)
    prepare(engine, kinds, frames["reference"], frames["clean"], end=later, version="2")
    real = app.drift_result
    calls = []

    def first_fails(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("Evidently cannot compute this window")
        return real(*args, **kwargs)

    monkeypatch.setattr(app, "drift_result", first_fails)
    assert app.run_once(engine) == (2, 0, 0)
    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(app.monitoring_metrics).where(
                app.monitoring_metrics.c.metric == "drift_share"
            )
        ).mappings()
        by_end = {r["window_end"].replace(tzinfo=UTC): r for r in rows}
    failed, healthy = by_end[WINDOW_END], by_end[later]
    assert (failed["value"], failed["status"]) == (None, "unavailable")
    assert failed["details"]["reason"] == "processing_failed"
    assert healthy["status"] == "ok" and healthy["details"]["model_version"] == "2"
    assert pending_drift(engine) == []
    assert app.run_once(engine) == (0, 0, 0)
    assert len(calls) == 2


def test_permanent_classification_error_is_unavailable_once(engine, monkeypatch):
    prepare_performance(engine, [0.9, 0.1] * 200, [1, 0] * 200)

    def broken(labelled):
        raise RuntimeError("the classification report returned []")

    monkeypatch.setattr(app, "classification_result", broken)
    assert app.run_once(engine) == (0, 1, 0)
    rows = metrics(engine, "classification")
    assert {m: (r["value"], r["status"]) for m, r in rows.items()} == {
        "precision": (None, "unavailable"),
        "recall": (None, "unavailable"),
    }
    assert rows["precision"]["details"]["reason"] == "processing_failed"
    assert app.run_once(engine) == (0, 0, 0)


def test_permanent_threshold_error_is_unavailable_once(
    engine, frames, kinds, calibration_windows, monkeypatch
):
    prepare_calibration(engine, kinds, frames, calibration_windows[:2])
    with engine.begin() as conn:
        conn.execute(app.monitoring_calibrations.update().values(n_windows=2))
    real = app.drift_result

    def calibration_fails(current, *args, **kwargs):
        if len(current) == 300:  # a calibration window, not the 450-row data window
            raise ValueError("Evidently cannot compute this window")
        return real(current, *args, **kwargs)

    monkeypatch.setattr(app, "drift_result", calibration_fails)
    assert app.run_once(engine) == (1, 0, 1)
    (row,) = thresholds(engine)
    assert (row["value"], row["status"]) == (None, "unavailable")
    assert row["details"]["reason"] == "processing_failed"
    assert app.run_once(engine) == (0, 0, 0)


def _set_reference_columns(engine, numerical, categorical, indicators=None) -> None:
    values = {"numerical_columns": numerical, "categorical_columns": categorical}
    if indicators is not None:
        values["indicator_columns"] = indicators
    with engine.begin() as conn:
        conn.execute(app.monitoring_references.update().values(**values))


@pytest.mark.parametrize(
    "columns",
    [
        lambda k: (None, k["categorical"]),
        lambda k: ([[c] for c in k["numerical"]], k["categorical"]),
        lambda k: ([], []),
        lambda k: (k["numerical"], [k["numerical"][0], *k["categorical"]]),
        lambda k: ([k["numerical"][0], *k["numerical"]], k["categorical"]),
        lambda k: ("amount_total", k["categorical"]),
    ],
    ids=["null", "nested_list", "both_empty", "overlap", "repeated", "string"],
)
def test_malformed_column_lists_are_unavailable_after_one_run(engine, frames, kinds, columns):
    """F5, F9: stored column lists of the wrong shape are columns_invalid, never retried."""
    prepare(engine, kinds, frames["reference"], frames["clean"])
    _set_reference_columns(engine, *columns(kinds))
    assert app.run_once(engine) == (1, 0, 0)
    rows = metrics(engine, "drift")
    assert rows["drift_share"]["status"] == "unavailable"
    assert rows["drift_share"]["details"]["reason"] == "columns_invalid"
    assert app.run_once(engine) == (0, 0, 0)


@pytest.mark.parametrize("status", ["ok", "unavailable"])
@pytest.mark.parametrize(
    "details", [["reason"], {"reason": {"code": "x"}}, {"reason": 3}], ids=["list", "object", "int"]
)
def test_pass_details_of_the_wrong_shape_are_unavailable(engine, frames, kinds, status, details):
    """F6: ``details`` that is not an object, or a ``reason`` that is not a string."""
    prepare(engine, kinds, frames["reference"], frames["clean"], status=status)
    with engine.begin() as conn:
        conn.execute(app.monitoring_passes.update().values(details=details))
    assert app.run_once(engine) == (1, 0, 0)
    rows = metrics(engine, "drift")
    assert {m: (r["value"], r["status"]) for m, r in rows.items()} == dict.fromkeys(
        app.DRIFT_METRICS, (None, "unavailable")
    )
    assert rows["drift_share"]["details"]["reason"] == "details_invalid"
    assert app.run_once(engine) == (0, 0, 0)


def test_calibration_details_of_the_wrong_shape_are_unavailable(engine, frames, kinds):
    prepare_calibration(engine, kinds, frames, [], status="unavailable", details={"reason": "x"})
    with engine.begin() as conn:
        conn.execute(app.monitoring_calibrations.update().values(details=["x"]))
    assert app.run_once(engine) == (1, 0, 1)
    (row,) = thresholds(engine)
    assert row["status"] == "unavailable" and row["details"]["reason"] == "details_invalid"
    assert app.run_once(engine) == (0, 0, 0)


def test_unknown_pass_status_is_unavailable(engine, frames, kinds):
    """F10: a status the flows container never writes is not copied to consumers."""
    prepare(engine, kinds, frames["reference"], frames["clean"], status="garbage")
    later = WINDOW_END + timedelta(minutes=5)
    prepare_performance(engine, [0.9, 0.1] * 200, [1, 0] * 200, status="garbage", end=later)
    assert app.run_once(engine) == (1, 1, 0)
    for kind in ("drift", "classification"):
        rows = metrics(engine, kind)
        assert {r["status"] for r in rows.values()} == {"unavailable"}
        assert {r["details"]["reason"] for r in rows.values()} == {"status_invalid"}


def test_unknown_calibration_status_is_unavailable(engine, frames, kinds):
    prepare_calibration(engine, kinds, frames, [], status="garbage")
    app.run_once(engine)
    (row,) = thresholds(engine)
    assert row["status"] == "unavailable" and row["details"]["reason"] == "status_invalid"


def _set_calibration(engine, **values) -> None:
    with engine.begin() as conn:
        conn.execute(app.monitoring_calibrations.update().values(**values))


def _set_calibration_windows(engine, posting_ids) -> None:
    with engine.begin() as conn:
        conn.execute(app.monitoring_calibration_windows.update().values(posting_ids=posting_ids))


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda e: _set_calibration(e, q=1.5),
        lambda e: _set_calibration(e, q=-0.1),
        lambda e: _set_calibration(e, n_windows=0),
        lambda e: _set_calibration(e, window_size=0),
        lambda e: _set_calibration_windows(e, sa.JSON.NULL),
        lambda e: _set_calibration_windows(e, [{"id": "x"}] * 300),
        lambda e: _set_calibration_windows(e, "x" * 300),
    ],
    ids=[
        "q_above_1",
        "q_negative",
        "no_windows",
        "empty_windows",
        "ids_null",
        "ids_objects",
        "ids_string",
    ],
)
def test_malformed_calibration_is_unavailable_after_one_run(
    engine, frames, kinds, calibration_windows, corrupt
):
    """F7: calibration parameters or windows of the wrong value or shape."""
    prepare_calibration(engine, kinds, frames, calibration_windows[:2])
    _set_calibration(engine, n_windows=2)
    corrupt(engine)
    assert app.run_once(engine) == (1, 0, 1)
    (row,) = thresholds(engine)
    assert (row["value"], row["status"]) == (None, "unavailable")
    assert row["details"]["reason"] == "calibration_invalid"
    assert app.run_once(engine) == (0, 0, 0)


def test_repeated_id_in_a_calibration_window_is_invalid(engine, frames, kinds):
    """F11: a population larger than a window is drawn without replacement, so a window that
    repeats an id is corrupted. (With a smaller population, as in the fixture's 147 entries for
    300-entry windows, repeats are the draw itself: see the quantile test above.)"""
    first = str(frames["calibration"]["posting_id"].iloc[0])
    prepare_calibration(engine, kinds, frames, [[first] * 10])
    _set_calibration(engine, window_size=10)
    assert len(frames["calibration"]) >= 10
    app.run_once(engine)
    (row,) = thresholds(engine)
    assert row["status"] == "unavailable" and row["details"]["reason"] == "calibration_invalid"


@pytest.mark.parametrize(
    "indicators",
    [
        lambda k: None,
        lambda k: "is_round_100",
        lambda k: [["is_round_100"]],
        lambda k: ["is_round_100", "is_round_100"],
        lambda k: ["not_a_column"],
        lambda k: [k["numerical"][0]],
    ],
    ids=["null", "string", "nested_list", "repeated", "unknown", "numerical"],
)
def test_malformed_indicator_lists_are_unavailable_after_one_run(engine, frames, kinds, indicators):
    """Round 6: the declared indicator list is validated like the other column lists."""
    prepare(engine, kinds, frames["reference"], frames["clean"])
    with engine.begin() as conn:
        conn.execute(app.monitoring_references.update().values(indicator_columns=indicators(kinds)))
    assert app.run_once(engine) == (1, 0, 0)
    rows = metrics(engine, "drift")
    assert rows["drift_share"]["status"] == "unavailable"
    assert rows["drift_share"]["details"]["reason"] == "columns_invalid"
    assert app.run_once(engine) == (0, 0, 0)


def test_first_digit_with_an_all_ones_reference_still_rejects_a_boolean(engine, frames, kinds):
    """Round 6: indicators are declared, never inferred from values. A reference whose every
    ``first_digit`` is 1 does not make that column an indicator: ``true`` stays invalid."""
    assert "first_digit" in kinds["categorical"] and "first_digit" not in kinds["indicator"]
    reference = frames["reference"].assign(first_digit=1)
    prepare(engine, kinds, reference, frames["clean"])
    _set_feature(engine, "w0", "first_digit", True)
    assert app.run_once(engine) == (1, 0, 0)
    rows = metrics(engine, "drift")
    assert rows["drift_share"]["status"] == "unavailable"
    assert rows["drift_share"]["details"]["reason"] == "features_invalid"


def test_boolean_in_a_column_declared_an_indicator_is_accepted(engine, frames, kinds):
    """The declared list, not the values, decides: once ``first_digit`` is declared an
    indicator (as a test of the mechanism only), a boolean there is read as 0/1."""
    prepare(engine, kinds, frames["reference"], frames["clean"])
    _set_reference_columns(
        engine, kinds["numerical"], kinds["categorical"], [*kinds["indicator"], "first_digit"]
    )
    _set_feature(engine, "w0", "first_digit", True)
    app.run_once(engine)
    assert metrics(engine, "drift")["drift_share"]["status"] == "ok"


def test_boolean_in_a_categorical_column_that_is_not_an_indicator_is_invalid(engine, frames, kinds):
    """F8: ``first_digit`` takes the values 1-9, so a JSON boolean there is not read as 1."""
    prepare(engine, kinds, frames["reference"], frames["clean"])
    assert "first_digit" in kinds["categorical"]
    _set_feature(engine, "w0", "first_digit", True)
    assert app.run_once(engine) == (1, 0, 0)
    rows = metrics(engine, "drift")
    assert rows["drift_share"]["status"] == "unavailable"
    assert rows["drift_share"]["details"]["reason"] == "features_invalid"


def test_constant_numerical_column_in_a_window_gets_its_drift_share(engine, frames, kinds):
    """F12: a numerical column constant within a window is measured as in production, under
    the suite's warnings-as-errors rule (numpy's invalid-value error is handled explicitly)."""
    window = frames["clean"].assign(amount_total=1000.0)
    prepare(engine, kinds, frames["reference"], window)
    assert app.run_once(engine) == (1, 0, 0)
    assert metrics(engine, "drift")["drift_share"]["status"] == "ok"


def test_window_under_the_reserved_unknown_version_is_unavailable_without_a_reference(engine):
    """Follow-up of round 5: the flows container writes a window whose scoring version could
    not be determined as ``unavailable`` under the reserved version ``unknown``, which has no
    reference, calibration or threshold. The worker copies the reason and never looks one up."""
    reason = {"reason": "window_load_failed"}
    with engine.begin() as conn:
        conn.execute(
            app.monitoring_passes.insert(),
            [
                {
                    "window_end": WINDOW_END,
                    "kind": kind,
                    "model_version": "unknown",
                    "n_entries": 0,
                    "status": "unavailable",
                    "details": reason if kind == "data" else {"reason": "data_pass_unavailable"},
                }
                for kind in ("data", "performance")
            ],
        )
    assert app.run_once(engine) == (1, 1, 0)
    drift, classification = metrics(engine, "drift"), metrics(engine, "classification")
    assert {r["status"] for r in [*drift.values(), *classification.values()]} == {"unavailable"}
    assert drift["drift_share"]["details"]["reason"] == "window_load_failed"
    assert drift["drift_share"]["details"]["model_version"] == "unknown"
    assert classification["recall"]["details"]["reason"] == "data_pass_unavailable"
    assert thresholds(engine) == []
    assert app.run_once(engine) == (0, 0, 0)


def test_processing_failures_of_a_run_are_summarised_as_one_error(
    engine, frames, kinds, monkeypatch, caplog
):
    """Follow-up 2 (R3): a run that wrote any processing_failed row ends with one ERROR summary,
    so a bug in this code is visible in the logs even though the loop keeps going. Bad-input
    codes add nothing to it, and the next run neither retries nor repeats the summary."""
    prepare(engine, kinds, frames["reference"], frames["clean"])
    later = WINDOW_END + timedelta(minutes=5)
    prepare(engine, kinds, frames["reference"], frames["clean"], end=later, status="garbage")

    def broken(*args, **kwargs):
        raise ValueError("Evidently cannot compute this window")

    monkeypatch.setattr(app, "drift_result", broken)
    with caplog.at_level("ERROR", logger="monitoring"):
        assert app.run_once(engine) == (2, 0, 0)
    summaries = [r for r in caplog.records if r.getMessage().startswith("run summary:")]
    assert [r.getMessage() for r in summaries] == [
        "run summary: 1 item(s) written as processing_failed; see the tracebacks above"
    ]
    assert summaries[0].levelname == "ERROR"
    caplog.clear()
    with caplog.at_level("ERROR", logger="monitoring"):
        assert app.run_once(engine) == (0, 0, 0)
    assert not [r for r in caplog.records if r.getMessage().startswith("run summary:")]


# A performance pass prepared after row loss can already carry the reduced count.
@pytest.mark.parametrize(
    ("remaining", "performance_count"), [(449, 449), (449, 450), (40, 450), (0, 450)]
)
def test_missing_window_rows_publish_no_evidently_measure(
    engine, frames, kinds, monkeypatch, remaining, performance_count
):
    window = frames["clean"].head(450)
    assert remaining < len(window)
    prepare(engine, kinds, frames["reference"], window)
    with engine.begin() as conn:
        # Label every entry before removing rows, as if a prepared handoff were damaged.
        conn.execute(
            app.monitoring_passes.insert(),
            {
                "kind": "performance",
                "window_end": WINDOW_END,
                "model_version": "1",
                "n_entries": performance_count,
                "status": "ok",
                "details": {},
            },
        )
        conn.execute(
            app.monitoring_window_labels.insert(),
            [
                {"window_end": WINDOW_END, "posting_id": f"w{i}", "label": i % 2}
                for i in range(len(window))
            ],
        )
        conn.execute(
            app.monitoring_window_rows.delete().where(
                app.monitoring_window_rows.c.posting_id.not_in([f"w{i}" for i in range(remaining)])
            )
        )

    def unexpected(*args):
        pytest.fail("Evidently was called with incomplete window rows")

    monkeypatch.setattr(app, "drift_result", unexpected)
    monkeypatch.setattr(app, "classification_result", unexpected)
    assert app.run_once(engine) == (1, 1, 0)
    for kind, names in (
        ("drift", app.DRIFT_METRICS),
        ("classification", app.CLASSIFICATION_METRICS),
    ):
        rows = metrics(engine, kind)
        assert set(rows) == set(names)
        for row in rows.values():
            assert (row["value"], row["status"], row["details"]["reason"]) == (
                None,
                "unavailable",
                "window_rows_incomplete",
            )
    assert app.run_once(engine) == (0, 0, 0)


def test_unreleased_labels_do_not_count_as_missing_window_rows(engine):
    scores = [0.9, 0.1] * 200
    prepare_performance(engine, scores, [1, 0] * 150)
    assert app.run_once(engine) == (0, 1, 0)
    for row in metrics(engine, "classification").values():
        assert (row["status"], row["value"], row["details"]["n"]) == ("ok", 1.0, 300)
