import mlflow
import numpy as np
import pandas as pd
import pytest
from conftest import FIXTURE
from helpers import make_entry

from jerisk.data.schema import TRAINING_COLUMNS
from jerisk.data.split import holdout_split, split_by_year
from jerisk.evaluation.topk import production_k, random_baseline_hit_rate, topk_hit_rate
from jerisk.features.build import entry_labels, fit_reference
from jerisk.registry import (
    PRODUCTION_ALIAS,
    REGISTERED_MODEL,
    load_reference_bundle,
    promote_if_better,
    promotion_decision,
)
from jerisk.training.flow import training_flow
from jerisk.training.risk_model import RiskModel, fit_risk_model

N_TRIALS = 2


def client() -> mlflow.MlflowClient:
    return mlflow.MlflowClient()


@pytest.fixture
def mlflow_tmp(tmp_path, monkeypatch, prefect_harness):
    """Fresh tracking store and model registry for one test."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.chdir(tmp_path)  # default artifact root lands under tmp_path
    return tmp_path


@pytest.fixture(scope="module")
def tiny_flow(tmp_path_factory, prefect_harness):
    """One training flow on the fixture, kept open so the registry can be read back."""
    root = tmp_path_factory.mktemp("registry")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{root}/mlflow.db")
        mp.chdir(root)
        yield training_flow(FIXTURE, n_trials=N_TRIALS)


@pytest.fixture(scope="module")
def packaged_tiny(tiny_flow):
    return mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL}@{PRODUCTION_ALIAS}")


@pytest.fixture(scope="module")
def tiny_parts(sample_ledger):
    train, holdout, _ = holdout_split(split_by_year(sample_ledger)[0])
    return train, holdout


@pytest.fixture(scope="module")
def holdout_lines(tiny_parts):
    return tiny_parts[1]


@pytest.fixture(scope="module")
def sample_lines(sample_ledger):
    return sample_ledger


# --- tests from the Task 4b brief ---------------------------------------------------------


def test_registered_artifact_beats_random(packaged_tiny, holdout_lines):  # test 3
    out = packaged_tiny.predict(holdout_lines[list(TRAINING_COLUMNS)])
    y = entry_labels(holdout_lines).loc[out.posting_id]
    assert topk_hit_rate(
        out.set_index("posting_id").score, y, production_k(len(y))
    ) > random_baseline_hit_rate(y)


def test_reference_bundle_loads(mlflow_tmp):
    v = training_flow(FIXTURE, n_trials=N_TRIALS).version
    assert load_reference_bundle(v).digit_profile.sum() == pytest.approx(1)


def test_scores_in_unit_interval(packaged_tiny, sample_lines):
    out = packaged_tiny.predict(sample_lines)
    assert out.score.between(0, 1).all()


def test_one_feature_moves_risk(packaged_tiny):  # single raw-field change only
    """The fixture selects lgbm_R (no time tier), so the brief's after-hours change cannot move
    its score. The amount is the raw field it uses most (``amount_total`` has the highest split
    importance), so the perturbation raises one entry's amount from 100 to 5,000.
    """
    base = make_entry(amount=100.0)
    moved = make_entry(amount=5000.0)
    assert packaged_tiny.predict(moved).score.iloc[0] > packaged_tiny.predict(base).score.iloc[0]


def test_first_version_promoted(mlflow_tmp):
    assert training_flow(FIXTURE, n_trials=N_TRIALS).promoted


def test_better_promoted_worse_not():
    assert promote_if_better(0.4, 0.3) and not promote_if_better(0.2, 0.3)


def test_registered_never_leaky(mlflow_tmp):
    training_flow(FIXTURE, n_trials=N_TRIALS)
    v = client().get_model_version_by_alias(REGISTERED_MODEL, PRODUCTION_ALIAS)
    assert client().get_run(v.run_id).data.tags.get("leaky") != "true"


# --- additional tests ---------------------------------------------------------------------


def test_packaged_model_scores_like_the_selected_run(tiny_flow, packaged_tiny, holdout_lines):
    """The registered artifact reproduces the selected run's holdout top-K hit rate."""
    out = packaged_tiny.predict(holdout_lines[list(TRAINING_COLUMNS)])
    y = entry_labels(holdout_lines).loc[out.posting_id]
    hit = topk_hit_rate(out.set_index("posting_id").score, y, production_k(len(y)))
    run = client().get_run(tiny_flow.run_id)
    assert hit == pytest.approx(run.data.metrics["holdout_topk_hit_rate"])
    assert hit == pytest.approx(run.data.metrics["packaged_holdout_topk_hit_rate"])


def test_outcome_matches_the_registry(tiny_flow, packaged_tiny, tiny_parts):
    version = client().get_model_version_by_alias(REGISTERED_MODEL, PRODUCTION_ALIAS)
    assert str(version.version) == tiny_flow.version and version.run_id == tiny_flow.run_id
    assert tiny_flow.training_ids == frozenset(tiny_parts[0]["posting_id"])
    tags = client().get_run(tiny_flow.run_id).data.tags
    assert tags["promotion_reason"] == tiny_flow.reason
    assert tags["promoted"] == "true"


def test_one_row_per_entry_and_extra_columns_ignored(packaged_tiny, holdout_lines):
    with_extras = packaged_tiny.predict(holdout_lines)
    plain = packaged_tiny.predict(holdout_lines[list(TRAINING_COLUMNS)])
    assert list(plain.columns) == ["posting_id", "score"]
    assert plain.posting_id.is_unique
    assert set(plain.posting_id) == set(holdout_lines.posting_id)
    pd.testing.assert_frame_equal(with_extras, plain)


def test_missing_required_column_is_a_clear_error(packaged_tiny, holdout_lines):
    with pytest.raises(ValueError, match="entered_date"):
        packaged_tiny.predict(holdout_lines.drop(columns=["entered_date"]))


def test_reference_bundle_contents(tiny_flow, packaged_tiny):
    bundle = load_reference_bundle(tiny_flow.version)
    assert bundle.digit_profile.shape == (9,)
    assert np.isfinite(bundle.mad_threshold) and bundle.mad_threshold > 0
    assert bundle.production_k_fraction == 0.01
    assert set(bundle.reference_features.index) == set(tiny_flow.training_ids)
    assert not any(c.startswith("jet_") for c in bundle.reference_features.columns)


def test_second_version_is_gated_against_production(mlflow_tmp):
    first = training_flow(FIXTURE, n_trials=N_TRIALS)
    second = training_flow(FIXTURE, n_trials=N_TRIALS)
    assert first.version != second.version
    # Same data and seed give the same holdout metric, and an equal candidate is promoted.
    assert second.promoted and "production" in second.reason
    alias = client().get_model_version_by_alias(REGISTERED_MODEL, PRODUCTION_ALIAS)
    assert str(alias.version) == second.version


def test_extra_audited_lines_need_validate_ledger(mlflow_tmp, sample_ledger):
    with pytest.raises(NotImplementedError, match="validate_ledger"):
        training_flow(FIXTURE, extra_audited_lines=sample_ledger, n_trials=N_TRIALS)


@pytest.mark.parametrize(
    ("candidate", "current", "random_rate", "promoted", "reason"),
    [
        (0.5, None, 0.01, True, "first version"),
        (0.01, None, 0.01, True, "first version; below random"),
        (0.4, 0.3, 0.01, True, "candidate 0.4000 >= production 0.3000"),
        (0.3, 0.3, 0.01, True, "candidate 0.3000 >= production 0.3000"),
        (0.2, 0.3, 0.01, False, "candidate 0.2000 < production 0.3000"),
    ],
)
def test_promotion_decision(candidate, current, random_rate, promoted, reason):
    assert promotion_decision(candidate, current, random_rate) == (promoted, reason)


def test_risk_model_never_packages_tier_j(tiny_parts):
    train, _ = tiny_parts
    with pytest.raises(ValueError, match="J"):
        fit_risk_model(train, "lgbm", "RTJ", {"n_estimators": 5}, seed=42)


def test_iforest_scores_are_scaled_with_training_bounds(tiny_parts):
    train, holdout = tiny_parts
    params = {"n_estimators": 50, "max_samples": "auto", "max_features": 1.0}
    model = fit_risk_model(train, "iforest", "RT", params, seed=42)
    assert isinstance(model, RiskModel)
    on_train = model.predict(None, train)
    assert on_train.score.min() == pytest.approx(0) and on_train.score.max() == pytest.approx(1)
    on_holdout = model.predict(None, holdout)
    assert on_holdout.score.between(0, 1).all()


def test_risk_model_uses_the_training_reference(tiny_parts):
    train, _ = tiny_parts
    model = fit_risk_model(train, "lgbm", "R", {"n_estimators": 5}, seed=42)
    assert model.reference == fit_reference(train)
