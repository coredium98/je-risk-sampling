import subprocess
from pathlib import Path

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
    build_reference_bundle,
    check_packaged_parity,
    load_reference_bundle,
    parse_digit_profile,
    promote_if_better,
    promotion_decision,
    register_and_promote,
)
from jerisk.training.flow import best_params, training_flow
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
    assert client().get_run(v.run_id).data.tags["leaky"] == "false"  # the tag must exist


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
    assert tags["promotion_code"] == "first_version"
    assert version.tags["promotion_code"] == "first_version"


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
    ("candidate", "current", "random_rate", "promoted", "code", "reason"),
    [
        (0.5, None, 0.01, True, "first_version", "first version"),
        (0.01, None, 0.01, True, "first_version_below_random", "first version; below random"),
        (0.4, 0.3, 0.01, True, "not_worse", "candidate 0.4000 >= production 0.3000"),
        (0.3, 0.3, 0.01, True, "not_worse", "candidate 0.3000 >= production 0.3000"),
        (0.2, 0.3, 0.01, False, "worse", "candidate 0.2000 < production 0.3000"),
    ],
)
def test_promotion_decision(candidate, current, random_rate, promoted, code, reason):
    assert promotion_decision(candidate, current, random_rate) == (promoted, code, reason)


def test_promotion_requires_the_same_holdout():
    assert promotion_decision(0.9, 0.3, 0.01, same_holdout=False) == (
        False,
        "holdout_mismatch",
        "holdout mismatch",
    )
    first = promotion_decision(0.9, None, 0.01, same_holdout=False)
    assert first == (True, "first_version", "first version")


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


# --- fix round 1: input contract, holdout check, bundled code ----------------------------


@pytest.fixture(scope="module")
def rt_model(tiny_parts):
    """An RT model, so dates and accounts both feed the score."""
    return fit_risk_model(tiny_parts[0], "lgbm", "RT", {"n_estimators": 50}, seed=42)


def _score(model, lines):
    return model.predict(None, lines)


def test_string_accounts_score_like_integer_accounts(rt_model, packaged_tiny, holdout_lines):
    as_text = holdout_lines.assign(gl_account=holdout_lines["gl_account"].astype(str))
    pd.testing.assert_frame_equal(_score(rt_model, as_text), _score(rt_model, holdout_lines))
    pd.testing.assert_frame_equal(
        packaged_tiny.predict(as_text), packaged_tiny.predict(holdout_lines)
    )


def test_iso_string_dates_score_like_datetimes(rt_model, holdout_lines):
    as_text = holdout_lines.copy()
    for column in ("posting_date", "document_date", "entered_date"):
        as_text[column] = as_text[column].dt.strftime("%Y-%m-%dT%H:%M:%S")
    pd.testing.assert_frame_equal(_score(rt_model, as_text), _score(rt_model, holdout_lines))


def test_numeric_strings_score_like_numbers(rt_model, holdout_lines):
    as_text = holdout_lines.assign(
        amount=holdout_lines["amount"].astype(str), tax_rate=holdout_lines["tax_rate"].astype(str)
    )
    pd.testing.assert_frame_equal(_score(rt_model, as_text), _score(rt_model, holdout_lines))


def _with_first_value(lines: pd.DataFrame, column: str, value) -> pd.DataFrame:
    changed = lines.copy()
    changed[column] = changed[column].astype(object)
    changed.iloc[0, changed.columns.get_loc(column)] = value
    return changed


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("gl_account", "abc"),
        ("gl_account", "1000.5"),
        ("gl_account", 1000.5),
        ("gl_account", None),
        ("amount", "abc"),
        ("amount", float("nan")),
        ("tax_rate", "abc"),
        ("cd_flag", "X"),
        ("cd_flag", None),
        ("entered_date", "not a date"),
        ("posting_date", None),
        ("document_date", "2024-13-45"),
    ],
)
def test_bad_values_raise_naming_the_column(rt_model, holdout_lines, column, value):
    with pytest.raises(ValueError, match=column):
        _score(rt_model, _with_first_value(holdout_lines, column, value))


def test_timezone_aware_dates_are_rejected(rt_model, holdout_lines):
    aware = holdout_lines.assign(entered_date=holdout_lines["entered_date"].dt.tz_localize("UTC"))
    with pytest.raises(ValueError, match="entered_date"):
        _score(rt_model, aware)


def test_empty_input_returns_an_empty_frame(rt_model, packaged_tiny, holdout_lines):
    for out in (
        _score(rt_model, holdout_lines.iloc[0:0]),
        packaged_tiny.predict(holdout_lines.iloc[0:0]),
    ):
        assert list(out.columns) == ["posting_id", "score"] and out.empty


def test_different_holdout_is_not_promoted(mlflow_tmp):
    first = training_flow(FIXTURE, n_trials=N_TRIALS)
    client().set_tag(first.run_id, "holdout_hash", "forged")
    second = training_flow(FIXTURE, n_trials=N_TRIALS)
    assert not second.promoted and second.reason == "holdout mismatch"
    tags = client().get_run(second.run_id).data.tags
    assert tags["promotion_reason"] == "holdout mismatch"
    assert tags["promotion_code"] == "holdout_mismatch"
    alias = client().get_model_version_by_alias(REGISTERED_MODEL, PRODUCTION_ALIAS)
    assert str(alias.version) == first.version


def test_model_carries_its_feature_code(tiny_flow):
    root = Path(
        mlflow.artifacts.download_artifacts(f"models:/{REGISTERED_MODEL}@{PRODUCTION_ALIAS}")
    )
    assert (root / "code" / "jerisk" / "features" / "build.py").is_file()
    assert (root / "code" / "jerisk" / "training" / "risk_model.py").is_file()


def test_run_is_tagged_with_the_git_commit(tiny_flow):
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent,
    ).stdout.strip()
    assert client().get_run(tiny_flow.run_id).data.tags["git_commit"] == head


def test_prefect_home_is_temporary(prefect_harness):
    from prefect.settings import get_current_settings

    assert Path(get_current_settings().home) == prefect_harness


# --- fix round 2: remaining review minors -------------------------------------------------


def test_a_run_is_registered_at_most_once(mlflow_tmp, tiny_parts):
    outcome = training_flow(FIXTURE, n_trials=N_TRIALS)
    train, holdout = tiny_parts
    run = client().get_run(outcome.run_id)
    model = fit_risk_model(
        train, run.data.params["family"], run.data.params["tiers"], best_params(outcome.run_id), 42
    )
    bundle = build_reference_bundle(train, holdout, model)
    versions_before = len(client().search_model_versions(f"name = '{REGISTERED_MODEL}'"))
    with pytest.raises(ValueError, match="already"):
        register_and_promote(outcome.run_id, model, bundle, holdout, random_rate=0.0)
    assert len(client().search_model_versions(f"name = '{REGISTERED_MODEL}'")) == versions_before


@pytest.mark.parametrize(
    "payload",
    [
        {"digits": list(range(9)), "profile": [1 / 9] * 9},
        {"digits": list(range(1, 10)), "profile": [1 / 8] * 8},
        {"profile": [1 / 9] * 9},
    ],
)
def test_digit_profile_layout_is_checked(payload):
    with pytest.raises(ValueError, match="digit"):
        parse_digit_profile(payload)


def test_digit_profile_layout_accepted():
    profile = parse_digit_profile({"digits": list(range(1, 10)), "profile": [1 / 9] * 9})
    assert profile.shape == (9,) and profile.sum() == pytest.approx(1)


def test_packaged_parity_is_required_for_lgbm():
    check_packaged_parity("lgbm", 0.6078431372549019, 0.6078431372549019)
    with pytest.raises(ValueError, match="parity"):
        check_packaged_parity("lgbm", 0.5, 0.6078)
    check_packaged_parity("iforest", 0.5, 0.6078)  # clipping can tie entries: not enforced
