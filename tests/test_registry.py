import subprocess
import threading
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from conftest import FIXTURE
from helpers import make_entry

import jerisk
from jerisk.data.schema import TRAINING_COLUMNS, DataValidationError, ledger_alerts
from jerisk.data.split import entry_ids_hash, holdout_split, split_by_year
from jerisk.evaluation.topk import production_k, random_baseline_hit_rate, topk_hit_rate
from jerisk.features.build import entry_labels, fit_reference
from jerisk.registry import (
    PRODUCTION_ALIAS,
    REGISTERED_MODEL,
    build_reference_bundle,
    check_packaged_parity,
    code_digest,
    load_reference_bundle,
    packaged_hit_rate,
    parse_digit_profile,
    parse_mad_threshold,
    parse_production_k_fraction,
    promote_if_better,
    promotion_decision,
    promotion_lock,
    register_and_promote,
)
from jerisk.training.flow import (
    EXPERIMENT_NAME,
    audited_training_lines,
    best_params,
    training_flow,
)
from jerisk.training.models import data_sha
from jerisk.training.risk_model import RiskModel, coerce_lines, fit_risk_model

N_TRIALS = 2


def client() -> mlflow.MlflowClient:
    return mlflow.MlflowClient()


@pytest.fixture
def mlflow_tmp(tmp_path, monkeypatch, prefect_harness):
    """Fresh tracking store and model registry for one test."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.setenv("JERISK_LOCK_DIR", str(tmp_path / "locks"))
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
    base, moved = (
        make_entry(entered="2024-03-06 10:00:00"),
        make_entry(entered="2024-03-06 23:30:00"),
    )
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
    mismatch = promotion_decision(0.9, 0.3, 0.01, holdout_status="mismatch")
    assert mismatch == (False, "holdout_mismatch", "holdout mismatch")
    unverified = promotion_decision(0.9, 0.3, 0.01, holdout_status="unverified")
    assert unverified[:2] == (False, "holdout_unverified")
    first = promotion_decision(0.9, None, 0.01, holdout_status="mismatch")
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
        {"digits": list(range(1, 10)), "profile": [0.0] * 9},
        {"digits": list(range(1, 10)), "profile": [0.2] * 9},
        {"digits": list(range(1, 10)), "profile": [-0.1, 0.3] + [0.8 / 7] * 7},
        {"digits": list(range(1, 10)), "profile": [float("nan")] + [1 / 8] * 8},
        {"digits": list(range(1, 10)), "profile": [float("inf")] + [0.0] * 8},
        {"digits": list(range(1, 10)), "profile": [10**309] + [0] * 8},  # PR #24 review round 2
    ],
)
def test_digit_profile_layout_is_checked(payload):
    with pytest.raises(ValueError, match="digit"):
        parse_digit_profile(payload)


@pytest.mark.parametrize(("payload", "kind"), [([], "list"), (None, "NoneType")])
def test_digit_profile_root_must_be_an_object(payload, kind):
    # PR #20 review: a JSON root that is not an object; load_version_bundle maps TypeError to
    # bundle_invalid like the layout ValueErrors.
    with pytest.raises(TypeError, match=f"expected a JSON object, got {kind}"):
        parse_digit_profile(payload)


def test_digit_profile_layout_accepted():
    profile = parse_digit_profile({"digits": list(range(1, 10)), "profile": [1 / 9] * 9})
    assert profile.shape == (9,) and profile.sum() == pytest.approx(1)


def test_packaged_parity_is_required_for_lgbm():
    check_packaged_parity("lgbm", 0.6078431372549019, 0.6078431372549019)
    with pytest.raises(ValueError, match="parity"):
        check_packaged_parity("lgbm", 0.5, 0.6078)
    check_packaged_parity("iforest", 0.5, 0.6078)  # clipping can tie entries: not enforced


# --- fix round 3 (Codex review of #12) ----------------------------------------------------


@pytest.fixture
def register_fake(mlflow_tmp, rt_model, tiny_parts):
    """Register ``rt_model`` against a hand-made Task 4a-like run with the given metadata."""
    train, holdout = tiny_parts
    bundle = build_reference_bundle(train, holdout, rt_model)
    hit = packaged_hit_rate(rt_model.predict(None, holdout), holdout)
    good_tags = {"holdout_hash": entry_ids_hash(holdout["posting_id"]), "leaky": "false"}
    mlflow.set_experiment(
        "fake-task4a-runs"
    )  # never reuse an experiment id cached for another store

    def register(tags=None, params=None, metric=hit, lines=holdout, drop=()):
        run_tags = {k: v for k, v in {**good_tags, **(tags or {})}.items() if k not in drop}
        with mlflow.start_run() as run:
            mlflow.set_tags(run_tags)
            mlflow.log_params({"family": "lgbm", "tiers": "RT", **(params or {})})
            mlflow.log_metric("holdout_topk_hit_rate", metric)
        version, promoted, reason = register_and_promote(
            run.info.run_id, rt_model, bundle, lines, random_rate=0.0
        )
        return run.info.run_id, version, promoted, reason

    return register


def _versions() -> int:
    return len(client().search_model_versions(f"name = '{REGISTERED_MODEL}'"))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"drop": ("holdout_hash",)}, "holdout_hash"),
        ({"tags": {"holdout_hash": ""}}, "holdout_hash"),
        ({"tags": {"leaky": "true"}}, "leaky"),
        ({"drop": ("leaky",)}, "leaky"),
        ({"params": {"family": "iforest"}}, "family"),
        ({"params": {"tiers": "R"}}, "tiers"),
        ({"tags": {"holdout_hash": entry_ids_hash(["x_1", "x_2"])}}, "holdout"),
    ],
)
def test_registration_requires_provenance(register_fake, kwargs, match):
    with pytest.raises(ValueError, match=match):
        register_fake(**kwargs)
    assert _versions() == 0


def test_holdout_passed_must_be_the_tagged_one(register_fake, tiny_parts):
    _, holdout = tiny_parts
    with pytest.raises(ValueError, match="holdout"):
        register_fake(lines=holdout.iloc[: len(holdout) // 2])
    assert _versions() == 0


def test_production_without_holdout_hash_is_unverified(register_fake):
    first_run, first, _, _ = register_fake()
    client().delete_tag(first_run, "holdout_hash")
    run_id, _, promoted, _ = register_fake()
    assert not promoted
    assert client().get_run(run_id).data.tags["promotion_code"] == "holdout_unverified"
    alias = client().get_model_version_by_alias(REGISTERED_MODEL, PRODUCTION_ALIAS)
    assert str(alias.version) == first


def test_gate_compares_packaged_scores_not_the_logged_metric(register_fake):
    first_run, first, _, _ = register_fake()
    client().log_metric(first_run, "holdout_topk_hit_rate", 1.0)  # forge production's raw value
    run_id, _, promoted, _ = register_fake()
    tags = client().get_run(run_id).data.tags
    assert promoted and tags["promotion_code"] == "not_worse"
    assert tags["gate_candidate_hit_rate"] == tags["gate_production_hit_rate"]
    assert tags["gate_production_version"] == first
    assert float(tags["task4a_holdout_topk_hit_rate"]) == pytest.approx(
        float(tags["gate_candidate_hit_rate"])
    )


def test_iforest_tie_straddling_k_is_scored_as_served(tiny_parts):
    """Clipping ties entries at the top; the gate uses the tie-aware hit rate of served scores."""
    train, holdout = tiny_parts
    params = {"n_estimators": 50, "max_samples": "auto", "max_features": 1.0}
    model = fit_risk_model(train, "iforest", "RT", params, seed=42)
    x = model.features(holdout)
    raw = pd.Series(model.raw_scores(x), index=x.index)
    k = production_k(len(raw))
    model.bounds = (float(raw.min()), float(raw.nlargest(k + 3).iloc[-1]))  # k + 3 clip to 1
    served = model.predict(None, holdout)
    top = served.set_index("posting_id").score
    assert (top == 1.0).sum() > k  # the tie at the top straddles K
    labels = entry_labels(holdout).loc[top.index]
    assert packaged_hit_rate(served, holdout) == pytest.approx(labels[top == 1.0].mean())
    assert packaged_hit_rate(served, holdout) == pytest.approx(topk_hit_rate(top, labels, k))


def test_concurrent_alias_change_is_not_overwritten(register_fake, monkeypatch):
    first_run, first, _, _ = register_fake()
    source = client().get_model_version(REGISTERED_MODEL, first).source
    real_register = mlflow.register_model
    other = {}

    def interleaved(uri, name, **kwargs):
        mine = real_register(uri, name, **kwargs)
        # Another writer registers and promotes its own version meanwhile.
        theirs = client().create_model_version(name, source, run_id=first_run)
        client().set_registered_model_alias(name, PRODUCTION_ALIAS, theirs.version)
        other["version"] = str(theirs.version)
        return mine

    monkeypatch.setattr("jerisk.registry.mlflow.register_model", interleaved)
    run_id, _, promoted, _ = register_fake()
    assert not promoted
    assert client().get_run(run_id).data.tags["promotion_code"] == "alias_changed"
    alias = client().get_model_version_by_alias(REGISTERED_MODEL, PRODUCTION_ALIAS)
    assert str(alias.version) == other["version"]


def test_the_alias_is_set_while_the_promotion_lock_is_held(register_fake, monkeypatch):
    real_set = mlflow.MlflowClient.set_registered_model_alias
    seen = []

    def checked(self, name, alias, version):
        try:
            with promotion_lock(blocking=False):
                seen.append("free")
        except BlockingIOError:
            seen.append("held")
        return real_set(self, name, alias, version)

    monkeypatch.setattr(mlflow.MlflowClient, "set_registered_model_alias", checked)
    _, _, promoted, _ = register_fake()
    assert promoted and seen == ["held"]


def test_the_lock_directory_must_be_private(mlflow_tmp, monkeypatch):
    shared = mlflow_tmp / "shared-locks"
    shared.mkdir(mode=0o777)
    shared.chmod(0o777)
    monkeypatch.setenv("JERISK_LOCK_DIR", str(shared))
    with pytest.raises(PermissionError, match="private"), promotion_lock():
        pass


def test_a_competing_promotion_waits_and_is_gated_against_the_new_alias(register_fake):
    """Codex's interleaving: another writer moves the alias while a promotion is in progress."""
    first_run, first, _, _ = register_fake()
    source = client().get_model_version(REGISTERED_MODEL, first).source
    result = {}
    with promotion_lock():  # the other writer is inside its read-to-set section
        worker = threading.Thread(target=lambda: result.update(out=register_fake()))
        worker.start()
        worker.join(timeout=3)
        assert worker.is_alive()  # the candidate waits instead of reading the alias now
        theirs = client().create_model_version(REGISTERED_MODEL, source, run_id=first_run)
        client().set_registered_model_alias(REGISTERED_MODEL, PRODUCTION_ALIAS, theirs.version)
    worker.join(timeout=300)
    assert not worker.is_alive()
    run_id = result["out"][0]
    tags = client().get_run(run_id).data.tags
    assert tags["gate_production_version"] == str(theirs.version)  # compared with the new alias
    assert tags["promotion_code"] != "alias_changed"


def test_code_digest_matches_the_bundled_code(tiny_flow):
    uri = f"models:/{REGISTERED_MODEL}@{PRODUCTION_ALIAS}"
    root = Path(mlflow.artifacts.download_artifacts(uri))
    tag = client().get_run(tiny_flow.run_id).data.tags["code_digest"]
    assert tag == code_digest(root / "code" / "jerisk")
    assert tag == code_digest(Path(jerisk.__file__).parent)


def test_account_strings_parse_losslessly(holdout_lines):
    big = _with_first_value(holdout_lines, "gl_account", "999999999999")
    assert coerce_lines(big)["gl_account"].iloc[0] == 999999999999


@pytest.mark.parametrize("value", ["9007199254740993", "0", "-5", 10**12, "1e3", " 12 x"])
def test_out_of_range_or_malformed_accounts_raise(holdout_lines, value):
    with pytest.raises(ValueError, match="gl_account"):
        coerce_lines(_with_first_value(holdout_lines, "gl_account", value))


@pytest.mark.parametrize(
    ("column", "value"),
    [("amount", True), ("tax_rate", False), ("gl_account", True), ("amount", np.True_)],
)
def test_booleans_are_rejected_in_numeric_columns(holdout_lines, column, value):
    with pytest.raises(ValueError, match=column):
        coerce_lines(_with_first_value(holdout_lines, column, value))


def test_codex_probes_on_the_registered_artifact(packaged_tiny, holdout_lines):
    with pytest.raises(ValueError, match="gl_account"):
        packaged_tiny.predict(_with_first_value(holdout_lines, "gl_account", "9007199254740993"))
    with pytest.raises(ValueError, match="amount"):
        packaged_tiny.predict(_with_first_value(holdout_lines, "amount", True))


# --- extra audited lines (Task 1b validator wired in) -------------------------------------


def _audited(posting_id: str, **kwargs) -> pd.DataFrame:
    return make_entry(**kwargs).assign(posting_id=posting_id)


@pytest.fixture(scope="module")
def extra_lines() -> pd.DataFrame:
    """Three audited 2023 entries; the last is keyed after year-end (a ledger alert)."""
    return pd.concat(
        [
            _audited("audit_1", entered="2023-05-10 10:00:00", amount=250.0),
            _audited("audit_2", entered="2023-08-02 22:15:00", amount=9100.0),
            _audited(
                "audit_3",
                entered="2024-01-03 09:00:00",
                posting_date="2023-12-29",
                document_date="2023-12-29",
            ),
        ],
        ignore_index=True,
    )


def _runs_by_name(run_ids) -> dict:
    return {client().get_run(r).info.run_name: client().get_run(r) for r in run_ids}


def test_extra_lines_reach_only_the_non_j_training_set(mlflow_tmp, extra_lines, tiny_parts):
    train, holdout = tiny_parts
    assert set(ledger_alerts(extra_lines)["code"]) >= {"entered_after_year_end"}
    outcome = training_flow(FIXTURE, extra_audited_lines=extra_lines, n_trials=N_TRIALS)
    assert {"audit_1", "audit_2", "audit_3"} <= outcome.training_ids
    assert outcome.training_ids == frozenset(train["posting_id"]) | {
        "audit_1",
        "audit_2",
        "audit_3",
    }
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    top = client().search_runs(
        [experiment.experiment_id], filter_string="tags.extra_audited_entries != ''"
    )
    runs = {r.info.run_name: r for r in top if "mlflow.parentRunId" not in r.data.tags}
    base_sha = data_sha(pd.concat([train, holdout]))
    with_extra = data_sha(pd.concat([train, extra_lines, holdout]))
    assert with_extra != base_sha
    holdout_hash = entry_ids_hash(holdout["posting_id"])
    for name, run in runs.items():
        tags = run.data.tags
        assert tags["holdout_hash"] == holdout_hash  # the frozen holdout never moves
        if "RTJ" in name or name.startswith("baseline_"):
            # Baselines are fixed 2023 reference points: they never receive extra lines.
            assert (tags["data_sha"], tags["extra_audited_entries"]) == (base_sha, "0")
            assert tags["training_lines"] == "2023 training part"
        else:
            assert tags["training_lines"] == "2023 training part + extra audited lines"
            assert (tags["data_sha"], tags["extra_audited_entries"]) == (with_extra, "3")
            assert tags["extra_audited_data_sha"] == data_sha(extra_lines)
    assert {"baseline_random", "baseline_jet", "lgbm_RT", "lgbm_RTJ"} <= set(runs)
    bundle = load_reference_bundle(outcome.version)
    assert {"audit_1", "audit_2", "audit_3"} <= set(bundle.reference_features.index)


def test_invalid_extra_lines_raise_the_validator_code(mlflow_tmp, extra_lines):
    unbalanced = extra_lines.copy()
    unbalanced.loc[0, "amount"] = 999.0
    with pytest.raises(DataValidationError) as raised:
        training_flow(FIXTURE, extra_audited_lines=unbalanced, n_trials=N_TRIALS)
    assert raised.value.code == "entry_unbalanced"
    assert mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None  # nothing was run


def test_extra_lines_overlapping_training_or_holdout_are_rejected(extra_lines, tiny_parts):
    train, holdout = tiny_parts
    for taken in (train["posting_id"].iloc[0], holdout["posting_id"].iloc[0]):
        clash = extra_lines.assign(posting_id=extra_lines["posting_id"].replace({"audit_1": taken}))
        with pytest.raises(ValueError, match="posting_id"):
            audited_training_lines(clash, train, holdout)


def test_a_replayed_2024_ledger_entry_is_accepted(sample_ledger, tiny_parts):
    """Audited 2024 extras are DIB 2024 entries replayed by the simulator: not a collision."""
    train, holdout = tiny_parts
    _, lines_2024 = split_by_year(sample_ledger)
    replayed = lines_2024[lines_2024["posting_id"] == lines_2024["posting_id"].iloc[0]]
    accepted = audited_training_lines(replayed, train, holdout)
    assert set(accepted["posting_id"]) == set(replayed["posting_id"])


def test_extra_lines_with_alerts_are_accepted(extra_lines, tiny_parts):
    accepted = audited_training_lines(extra_lines, *tiny_parts)
    assert set(accepted["posting_id"]) == {"audit_1", "audit_2", "audit_3"}


def test_audited_2024_entry_reaches_training_and_holdout_is_unchanged(
    mlflow_tmp, extra_lines, tiny_parts
):
    """Audited 2024 entries are training data: Task 9b retrains on released 2024 ground truth."""
    _, holdout = tiny_parts
    audited_2024 = pd.concat([extra_lines, _audited("audit_4", entered="2024-02-01 10:00:00")])
    outcome = training_flow(FIXTURE, extra_audited_lines=audited_2024, n_trials=N_TRIALS)
    assert "audit_4" in outcome.training_ids
    tags = client().get_run(outcome.run_id).data.tags
    assert tags["holdout_hash"] == entry_ids_hash(holdout["posting_id"])
    assert tags["extra_audited_entries"] == "4"


# --- PR #20 round 5: bundle values are validated at load, never coerced ---------------------


def _profile(shares):
    return {"digits": list(range(1, 10)), "profile": shares}


@pytest.mark.parametrize(
    "shares",
    [
        [0.5] * 9,  # sums to 4.5
        [-0.1, 0.3, 0.2, 0.2, 0.1, 0.1, 0.1, 0.05, 0.05],  # a negative share
        ["0.301", *[0.699 / 8] * 8],  # a string
        [True, *[0.0] * 8],  # a boolean read as 1.0 before
        [None] * 9,  # nulls read as NaN before
        [float("nan"), *[1 / 8] * 8],
        [10**400, *[0.0] * 8],  # beyond float range: OverflowError before
    ],
    ids=["sum", "negative", "string", "boolean", "null", "nan", "beyond_float"],
)
def test_digit_profile_values_are_checked(shares):
    with pytest.raises((ValueError, TypeError), match="digit_profile.json"):
        parse_digit_profile(_profile(shares))


@pytest.mark.parametrize(
    "value",
    [True, float("nan"), float("inf"), -0.01, 1.5, "0.012", None, 10**400],
    ids=["boolean", "nan", "inf", "negative", "above_one", "string", "null", "beyond_float"],
)
def test_mad_threshold_must_be_a_number_in_the_unit_interval(value):
    with pytest.raises((ValueError, TypeError), match="mad_threshold"):
        parse_mad_threshold({"mad_threshold": value})


def test_mad_threshold_root_must_be_an_object():
    with pytest.raises(TypeError, match="expected a JSON object, got list"):
        parse_mad_threshold([])


@pytest.mark.parametrize("value", [0, -0.01, 1.01, True, "0.01", float("nan")])
def test_production_k_fraction_must_be_in_zero_one(value):
    with pytest.raises((ValueError, TypeError), match="production_k_fraction"):
        parse_production_k_fraction({"production_k_fraction": value})


def test_valid_bundle_values_are_accepted():
    assert parse_mad_threshold({"mad_threshold": 0.012}) == 0.012
    assert parse_mad_threshold({"mad_threshold": 0}) == 0.0
    assert parse_production_k_fraction({"production_k_fraction": 0.01}) == 0.01
    assert parse_production_k_fraction({"production_k_fraction": 1}) == 1.0


def test_replacing_alias_preserves_unfinished_predecessor_promotion(register_fake):
    _, previous, promoted, _ = register_fake()
    assert promoted
    registry = client()
    registry.delete_model_version_tag(REGISTERED_MODEL, previous, "promoted")
    _, successor, promoted, _ = register_fake()
    assert promoted and successor != previous
    assert registry.get_model_version(REGISTERED_MODEL, previous).tags["promoted"] == "true"
