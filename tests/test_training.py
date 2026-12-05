import dataclasses
import json

import mlflow
import pandas as pd
import pytest
from conftest import FIXTURE

from jerisk.data.split import entry_ids_hash, holdout_split, split_by_year
from jerisk.training import flow
from jerisk.training.flow import (
    EXPERIMENT_NAME,
    _fit_score,
    fold_features,
    make_folds,
    matrix_table,
    run_experiments,
    training_flow,
)
from jerisk.training.models import (
    IFOREST_GRID,
    ExperimentResult,
    data_sha,
    iforest_configs,
    select_best,
)

N_TRIALS = 2


@pytest.fixture(scope="module")
def tiny_split(sample_ledger):
    return holdout_split(split_by_year(sample_ledger)[0])


@pytest.fixture(scope="module")
def mlflow_uri(tmp_path_factory):
    root = tmp_path_factory.mktemp("mlflow")
    uri = f"sqlite:///{root}/mlflow.db"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MLFLOW_TRACKING_URI", uri)
        mp.chdir(root)  # any default relative artifact directory lands under tmp_path
        yield uri


@pytest.fixture(scope="module")
def reference_fits():
    """Sets of entries every ``fit_reference`` call saw while the tiny matrix ran."""
    return []


@pytest.fixture(scope="module")
def experiments_tiny(tiny_split, mlflow_uri, reference_fits):
    train, holdout, _ = tiny_split
    real = flow.fit_reference

    def spy(lines):
        reference_fits.append(frozenset(lines["posting_id"]))
        return real(lines)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(flow, "fit_reference", spy)
        return run_experiments(train, holdout, n_trials=N_TRIALS)


def test_full_matrix_present(experiments_tiny):
    expected = {"baseline_random", "baseline_jet"} | {
        f"{f}_{t}" for f in ("iforest", "lgbm") for t in ("R", "RT", "RTJ")
    }
    assert set(experiments_tiny) == expected


def test_rtj_tagged_leaky(experiments_tiny):
    rtj = [r for r in experiments_tiny.values() if r.tiers == "RTJ"]
    assert len(rtj) == 2 and all(r.leaky for r in rtj)


def test_selection_ignores_holdout_and_leaky(experiments_tiny):
    best = select_best(experiments_tiny)
    assert not best.leaky and best.family in ("iforest", "lgbm")
    assert best == max(
        (r for r in experiments_tiny.values() if not r.leaky and r.family != "baseline"),
        key=lambda r: (r.cv_topk_hit_rate, r.cv_pr_auc),
    )


def test_only_rtj_runs_are_leaky(experiments_tiny):
    for result in experiments_tiny.values():
        assert result.leaky == ("J" in result.tiers)


def test_baselines(experiments_tiny, tiny_split):
    random, jet = experiments_tiny["baseline_random"], experiments_tiny["baseline_jet"]
    assert (random.family, random.tiers, jet.family, jet.tiers) == (
        "baseline",
        "none",
        "baseline",
        "RT",
    )
    _, holdout, _ = tiny_split
    labels = holdout.groupby("posting_id")["label"].max()
    assert random.holdout_topk_hit_rate == pytest.approx(labels.mean())
    assert random.holdout_pr_auc == pytest.approx(labels.mean())  # no-skill PR reference level
    assert random.holdout_topk_recall == pytest.approx(3 / len(labels))  # K = 3 of 303


def test_every_top_level_run_logs_tags_params_and_metrics(experiments_tiny, tiny_split):
    train, holdout, holdout_hash = tiny_split
    expected_sha = data_sha(pd.concat([train, holdout]))
    client = mlflow.MlflowClient()
    metrics = {
        "cv_topk_hit_rate",
        "cv_pr_auc",
        "holdout_topk_hit_rate",
        "holdout_topk_recall",
        "holdout_pr_auc",
    }
    for name, result in experiments_tiny.items():
        run = client.get_run(result.run_id)
        assert run.info.run_name == name
        assert run.data.tags["holdout_hash"] == holdout_hash
        assert run.data.tags["data_sha"] == expected_sha
        assert run.data.tags["leaky"] == str(result.leaky).lower()
        assert metrics <= set(run.data.metrics)
        assert run.data.params["family"] == result.family
        assert run.data.params["tiers"] == result.tiers
        assert run.data.metrics["cv_topk_hit_rate"] == pytest.approx(result.cv_topk_hit_rate)
        assert run.data.metrics["holdout_pr_auc"] == pytest.approx(result.holdout_pr_auc)


def test_each_ml_run_has_one_nested_run_per_trial(experiments_tiny):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    client = mlflow.MlflowClient()
    for result in experiments_tiny.values():
        children = client.search_runs(
            [experiment.experiment_id],
            filter_string=f"tags.mlflow.parentRunId = '{result.run_id}'",
        )
        expected = 0 if result.family == "baseline" else N_TRIALS
        assert len(children) == expected
        for child in children:
            assert {"cv_topk_hit_rate", "cv_pr_auc"} <= set(child.data.metrics)
            assert not any(m.startswith("holdout") for m in child.data.metrics)


def test_holdout_metrics_are_probabilities(experiments_tiny):
    for result in experiments_tiny.values():
        for field in ("cv_topk_hit_rate", "cv_pr_auc", "holdout_topk_hit_rate"):
            assert 0.0 <= getattr(result, field) <= 1.0
        assert 0.0 <= result.holdout_topk_recall <= 1.0
        assert 0.0 < result.holdout_pr_auc <= 1.0


def _result(name, family, tiers, cv, cv_pr, holdout):
    return ExperimentResult(
        name=name,
        family=family,
        tiers=tiers,
        run_id=name,
        leaky="J" in tiers,
        cv_topk_hit_rate=cv,
        holdout_topk_hit_rate=holdout,
        holdout_topk_recall=holdout,
        holdout_pr_auc=holdout,
        cv_pr_auc=cv_pr,
    )


def test_select_best_never_looks_at_the_holdout():
    results = {
        "baseline_jet": _result("baseline_jet", "baseline", "RT", 0.9, 0.9, 0.9),
        "lgbm_RTJ": _result("lgbm_RTJ", "lgbm", "RTJ", 0.8, 0.8, 0.8),
        "lgbm_R": _result("lgbm_R", "lgbm", "R", 0.5, 0.2, 0.1),
        "iforest_RT": _result("iforest_RT", "iforest", "RT", 0.4, 0.9, 0.7),
    }
    assert select_best(results).name == "lgbm_R"
    flipped = {
        k: dataclasses.replace(r, holdout_topk_hit_rate=1 - r.holdout_topk_hit_rate)
        for k, r in results.items()
    }
    assert select_best(flipped).name == "lgbm_R"


def test_select_best_breaks_ties_by_cv_pr_auc():
    results = {
        "lgbm_R": _result("lgbm_R", "lgbm", "R", 0.5, 0.2, 0.9),
        "iforest_RT": _result("iforest_RT", "iforest", "RT", 0.5, 0.3, 0.1),
    }
    assert select_best(results).name == "iforest_RT"


def test_select_best_skips_a_leaky_run_with_the_highest_cv_score():
    results = {
        "lgbm_RTJ": _result("lgbm_RTJ", "lgbm", "RTJ", 0.9, 0.9, 0.9),
        "iforest_RTJ": _result("iforest_RTJ", "iforest", "RTJ", 0.8, 0.8, 0.8),
        "lgbm_RT": _result("lgbm_RT", "lgbm", "RT", 0.6, 0.5, 0.5),
        "iforest_R": _result("iforest_R", "iforest", "R", 0.3, 0.3, 0.3),
    }
    best = select_best(results)
    assert best.name == "lgbm_RT" and not best.leaky


def test_select_best_requires_a_non_leaky_ml_run():
    results = {"lgbm_RTJ": _result("lgbm_RTJ", "lgbm", "RTJ", 0.8, 0.8, 0.8)}
    with pytest.raises(ValueError):
        select_best(results)


def test_data_sha_is_order_independent(sample_ledger):
    shuffled = sample_ledger.sample(frac=1.0, random_state=0).reset_index(drop=True)
    assert data_sha(shuffled) == data_sha(sample_ledger)
    assert data_sha(sample_ledger[list(reversed(sample_ledger.columns))]) == data_sha(sample_ledger)
    changed = sample_ledger.copy()
    changed.loc[0, "amount"] += 1
    assert data_sha(changed) != data_sha(sample_ledger)


def test_entry_ids_hash_matches_holdout_split(tiny_split):
    _, holdout, holdout_hash = tiny_split
    assert entry_ids_hash(holdout["posting_id"]) == holdout_hash


def test_run_experiments_rejects_zero_trials(tiny_split, mlflow_uri):
    train, holdout, _ = tiny_split
    with pytest.raises(ValueError):
        run_experiments(train, holdout, n_trials=0)


def _param_set(params: dict) -> frozenset:
    return frozenset((k, str(v)) for k, v in params.items())


def _ranking_set(params: dict) -> frozenset:
    """Parameters that change the ``score_samples`` ranking (``contamination`` does not)."""
    return _param_set({k: v for k, v in params.items() if k != "contamination"})


def test_iforest_nested_runs_have_distinct_configurations(experiments_tiny):
    """MLflow-level check at the fixture budget (n_trials=2).

    The old grid only repeated rankings after 12 trials, so this test alone could not catch it;
    ``test_first_13_iforest_draws_have_distinct_rankings`` covers that defect at unit level.
    """
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    client = mlflow.MlflowClient()
    for tiers in ("R", "RT", "RTJ"):
        parent = experiments_tiny[f"iforest_{tiers}"].run_id
        children = client.search_runs(
            [experiment.experiment_id], filter_string=f"tags.mlflow.parentRunId = '{parent}'"
        )
        configs = {
            _param_set({k: v for k, v in c.data.params.items() if k != "trial"}) for c in children
        }
        assert len(configs) == N_TRIALS


def test_iforest_grid_only_varies_ranking_settings():
    assert len(IFOREST_GRID) >= 40
    assert {c["contamination"] for c in IFOREST_GRID} == {"auto"}
    assert len({_param_set(c) for c in IFOREST_GRID}) == len(IFOREST_GRID)
    assert {k for c in IFOREST_GRID for k in c} == {
        "n_estimators",
        "max_samples",
        "max_features",
        "contamination",
    }


@pytest.mark.parametrize("k", [1, 2, 20, len(IFOREST_GRID)])
def test_iforest_draw_is_distinct_and_reproducible(k):
    draw = iforest_configs(k, seed=42)
    assert len({_ranking_set(c) for c in draw}) == k
    assert draw == iforest_configs(k, seed=42)


def test_iforest_draw_covers_the_grid_not_its_first_rows():
    draw = iforest_configs(20, seed=42)
    assert {_param_set(c) for c in draw} != {_param_set(c) for c in IFOREST_GRID[:20]}
    assert draw != iforest_configs(20, seed=7)


def test_iforest_draw_rejects_a_budget_larger_than_the_grid():
    with pytest.raises(ValueError):
        iforest_configs(len(IFOREST_GRID) + 1, seed=42)


@pytest.mark.parametrize("seed", [0, 42])
def test_first_13_iforest_draws_have_distinct_rankings(seed):
    # The old grid (contamination outermost, 12 ranking-relevant rows) fails this at draw 13.
    draw = iforest_configs(13, seed=seed)
    assert len({_ranking_set(c) for c in draw}) == 13


def _experiment_run_count() -> int:
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        return 0
    return len(mlflow.MlflowClient().search_runs([experiment.experiment_id], max_results=1000))


def test_run_experiments_rejects_a_budget_above_the_iforest_grid_before_any_run(
    tiny_split, mlflow_uri
):
    train, holdout, _ = tiny_split
    before = _experiment_run_count()
    with pytest.raises(ValueError, match="grid"):
        run_experiments(train, holdout, n_trials=len(IFOREST_GRID) + 1)
    assert _experiment_run_count() == before


def test_matrix_table_formats_one_row():
    result = ExperimentResult(
        name="lgbm_RT",
        family="lgbm",
        tiers="RT",
        run_id="abc",
        leaky=False,
        cv_topk_hit_rate=0.59514,
        holdout_topk_hit_rate=0.6078,
        holdout_topk_recall=0.72941,
        holdout_pr_auc=0.64949,
        cv_pr_auc=0.68366,
    )
    assert matrix_table({"lgbm_RT": result}).splitlines() == [
        (
            "| name | family | tiers | leaky | cv_topk_hit_rate | cv_pr_auc "
            "| holdout_topk_hit_rate | holdout_topk_recall | holdout_pr_auc |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
        "| lgbm_RT | lgbm | RT | false | 0.5951 | 0.6837 | 0.6078 | 0.7294 | 0.6495 |",
    ]


def test_fit_score_rejects_an_unknown_family():
    x = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0]})
    y = pd.Series([0, 1, 0, 1])
    with pytest.raises(ValueError, match="family"):
        _fit_score("lgmb", x, y, x, {}, 42)


def _fold0(train):
    labels = train.groupby("posting_id")["label"].max().sort_index()
    return make_folds(labels, seed=42)[0]


def test_fold_features_treat_validation_only_account_and_user_as_unknown(tiny_split):
    train, _, _ = tiny_split
    fit_ids, val_ids = _fold0(train)
    target = val_ids[0]
    lines = train.copy()
    debit = lines.index[(lines["posting_id"] == target) & (lines["cd_flag"] == "D")]
    lines.loc[debit, "gl_account"] = 9999  # account seen only in the validation fold
    lines.loc[lines["posting_id"] == target, "user"] = "ValidationOnlyUser"
    x_fit, x_val = fold_features(lines, fit_ids, val_ids, "R")
    assert "account_9999" not in x_val.columns and "user_ValidationOnlyUser" not in x_val.columns
    assert x_val.loc[target, "account_unknown"] == 1
    assert x_val.loc[target, "user_unknown"] == 1
    assert list(x_fit.columns) == list(x_val.columns)
    assert list(x_fit.index) == list(fit_ids) and list(x_val.index) == list(val_ids)


def test_fold_features_do_not_depend_on_validation_rows(tiny_split):
    train, _, _ = tiny_split
    fit_ids, val_ids = _fold0(train)
    target, others = val_ids[0], val_ids[1:]
    _, x_val = fold_features(train, fit_ids, val_ids, "R")
    changed = train.copy()
    other_rows = changed["posting_id"].isin(others)
    changed.loc[other_rows, "amount"] = changed.loc[other_rows, "amount"] * 10
    _, x_val_changed = fold_features(changed, fit_ids, val_ids, "R")
    assert x_val_changed.loc[target, "amount_pct_in_account"] == pytest.approx(
        x_val.loc[target, "amount_pct_in_account"]
    )
    assert x_val_changed.loc[target].equals(x_val.loc[target])


def test_cv_fits_one_reference_per_fold_on_fitting_entries_only(
    experiments_tiny, tiny_split, reference_fits
):
    train, _, _ = tiny_split
    labels = train.groupby("posting_id")["label"].max().sort_index()
    expected = {frozenset(labels.index)} | {
        frozenset(fit) for fit, _ in make_folds(labels, seed=42)
    }
    assert set(reference_fits) == expected


def test_run_experiments_rejects_overlapping_entries_before_any_run(tiny_split, mlflow_uri):
    train, holdout, _ = tiny_split
    shared = sorted(holdout["posting_id"].unique())[:6]
    leaked = pd.concat([train, holdout[holdout["posting_id"].isin(shared)]])
    before = _experiment_run_count()
    with pytest.raises(ValueError, match="overlap") as excinfo:
        run_experiments(leaked, holdout, n_trials=1)
    assert _experiment_run_count() == before
    message = str(excinfo.value)
    assert sum(pid in message for pid in shared) == 5


def test_random_baseline_pr_auc_is_labelled_as_no_skill_reference(experiments_tiny):
    run = mlflow.MlflowClient().get_run(experiments_tiny["baseline_random"].run_id)
    assert "no-skill" in run.data.tags["pr_auc_definition"]


def test_training_flow_logs_the_training_ids_artifact(tmp_path, monkeypatch, prefect_harness):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.setenv("JERISK_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.chdir(tmp_path)
    outcome = training_flow(FIXTURE, n_trials=N_TRIALS)
    path = mlflow.MlflowClient().download_artifacts(outcome.run_id, "training_ids.json")
    with open(path, encoding="utf-8") as handle:
        artifact = json.load(handle)
    assert artifact["training_ids"] == sorted(outcome.training_ids)
    assert artifact["training_ids"]
    assert artifact["extra_audited_ids"] == []
