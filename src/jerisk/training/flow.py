"""Training experiment matrix tracked in MLflow, with model selection by cross-validation.

Matrix: ``baseline_random``, ``baseline_jet`` and ``{iforest, lgbm} x {R, RT, RTJ}``. Tuning and
selection use 5-fold stratified CV inside the training part only; the frozen holdout is scored
once per run, after tuning, for the final report.

Run on the full DIB data with ``python -m jerisk.training.flow --n-trials N``.
"""

import argparse
import os
from collections.abc import Callable
from pathlib import Path

import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from jerisk.baselines.jet import fit_jet_config, jet_rule_score
from jerisk.data.download import fetch_dib, load_ledger
from jerisk.data.split import entry_ids_hash, holdout_split, split_by_year
from jerisk.evaluation.topk import (
    production_k,
    random_baseline_hit_rate,
    topk_hit_rate,
    topk_recall,
)
from jerisk.features.build import ReferenceStats, build_entry_features, entry_labels, fit_reference
from jerisk.training.models import (
    IFOREST_GRID,
    ML_FAMILIES,
    ExperimentResult,
    data_sha,
    iforest_configs,
    iforest_scores,
    lgbm_scores,
    select_best,
    suggest_lgbm_params,
)

EXPERIMENT_NAME = "je-risk-sampling"
N_FOLDS = 5
TIER_SETS: tuple[str, ...] = ("R", "RT", "RTJ")
LOCAL_TRACKING_URI = "sqlite:///mlruns-local/mlflow.db"

# Scores the validation entries of fold ``i`` from a model fitted on its fitting entries.
ScoreFn = Callable[[int], pd.Series]
Folds = list[tuple[pd.Index, pd.Index]]


def is_leaky(tiers: str) -> bool:
    """Tier J holds the dataset's own JET flags, which the labels were partly built from."""
    return "J" in tiers


def make_folds(labels: pd.Series, seed: int) -> Folds:
    """Stratified K-fold over entries; the same folds serve every family and tier set."""
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    return [
        (labels.index[fit], labels.index[val])
        for fit, val in cv.split(np.zeros(len(labels)), labels.to_numpy())
    ]


def _metrics(scores: pd.Series, labels: pd.Series) -> tuple[float, float]:
    """Top-K hit rate at the production budget and PR-AUC on one scored population."""
    labels = labels.loc[scores.index]
    k = production_k(len(labels))
    return topk_hit_rate(scores, labels, k), float(average_precision_score(labels, scores))


def cv_metrics(folds: Folds, labels: pd.Series, score: ScoreFn) -> tuple[float, float]:
    """Mean over folds of the top-K hit rate and of PR-AUC."""
    per_fold = [_metrics(score(i), labels) for i in range(len(folds))]
    hit, pr_auc = np.mean(per_fold, axis=0)
    return float(hit), float(pr_auc)


def _holdout_metrics(scores: pd.Series, labels: pd.Series) -> dict[str, float]:
    k = production_k(len(labels))
    hit, pr_auc = _metrics(scores, labels)
    return {
        "holdout_topk_hit_rate": hit,
        "holdout_topk_recall": topk_recall(scores, labels, k),
        "holdout_pr_auc": pr_auc,
    }


def fold_features(
    train_lines: pd.DataFrame, fit_ids: pd.Index, score_ids: pd.Index, tiers: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features of one CV fold, with the reference fitted on the fold's fitting entries only.

    Both sides are transformed with that fold reference, so a validation entry's percentiles
    and its account and user vocabulary never depend on validation rows: an account or user
    seen only in the validation fold is "unknown" there, as it would be for an unseen entry.
    """
    by_entry = train_lines["posting_id"]
    ref = fit_reference(train_lines[by_entry.isin(fit_ids)])
    x = build_entry_features(train_lines, ref, set(tiers))
    return x.loc[fit_ids], x.loc[score_ids]


class _Context:
    """Training and holdout data shared by every run of one matrix."""

    def __init__(self, train_lines: pd.DataFrame, holdout_lines: pd.DataFrame, seed: int):
        self.train_lines, self.holdout_lines, self.seed = train_lines, holdout_lines, seed
        # The whole-training-part reference serves only the final holdout evaluation. CV folds
        # fit their own reference on their fitting entries (``fold_features``), so validation
        # rows never shape the statistics used to score them.
        self.ref: ReferenceStats = fit_reference(train_lines)
        self.y_train = entry_labels(train_lines)
        self.y_holdout = entry_labels(holdout_lines)
        self.folds = make_folds(self.y_train, seed)
        self.tags = {
            "holdout_hash": entry_ids_hash(holdout_lines["posting_id"]),
            "data_sha": data_sha(pd.concat([train_lines, holdout_lines])),
        }
        self._features: dict[tuple[str, str], pd.DataFrame] = {}
        self._fold_features: dict[tuple[int, str], tuple[pd.DataFrame, pd.DataFrame]] = {}

    def fold(self, i: int, tiers: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Cached ``(x_fit, x_val)`` of fold ``i``, built with that fold's own reference."""
        if (i, tiers) not in self._fold_features:
            fit_ids, val_ids = self.folds[i]
            self._fold_features[(i, tiers)] = fold_features(
                self.train_lines, fit_ids, val_ids, tiers
            )
        return self._fold_features[(i, tiers)]

    def features(self, part: str, tiers: str) -> pd.DataFrame:
        """Features built with the whole-training-part reference, for the final evaluation."""
        if (part, tiers) not in self._features:
            lines, labels = (
                (self.train_lines, self.y_train)
                if part == "train"
                else (self.holdout_lines, self.y_holdout)
            )
            x = build_entry_features(lines, self.ref, set(tiers))
            self._features[(part, tiers)] = x.loc[labels.index]
        return self._features[(part, tiers)]


def _tracked(
    ctx: _Context,
    name: str,
    family: str,
    tiers: str,
    params: dict,
    compute: Callable[[], dict],
    tags: dict | None = None,
) -> ExperimentResult:
    """Run ``compute`` inside a top-level MLflow run and log its tags, params and metrics.

    Opening the run with ``with`` ends it (as FAILED) if ``compute`` raises.
    """
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({**ctx.tags, "leaky": str(is_leaky(tiers)).lower(), **(tags or {})})
        mlflow.log_params({"family": family, "tiers": tiers, "seed": ctx.seed, **params})
        metrics = compute()
        mlflow.log_metrics(metrics)
    return ExperimentResult(
        name=name,
        family=family,
        tiers=tiers,
        run_id=run.info.run_id,
        leaky=is_leaky(tiers),
        cv_topk_hit_rate=metrics["cv_topk_hit_rate"],
        holdout_topk_hit_rate=metrics["holdout_topk_hit_rate"],
        holdout_topk_recall=metrics["holdout_topk_recall"],
        holdout_pr_auc=metrics["holdout_pr_auc"],
        cv_pr_auc=metrics["cv_pr_auc"],
    )


def no_skill_pr_level(labels: pd.Series) -> float:
    """Label prevalence: the PR-curve level of a classifier with no skill."""
    return float(labels.mean())


def _run_random(ctx: _Context) -> ExperimentResult:
    """Uniform random ranking: expected hit rate is prevalence, expected recall is K/n.

    Its PR-AUC columns hold label prevalence, the no-skill PR reference level. That is not the
    expected average precision of a random ranking, which is higher on finite samples.
    """

    def compute() -> dict:
        folds = [ctx.y_train.loc[val] for _, val in ctx.folds]
        y = ctx.y_holdout
        return {
            "cv_topk_hit_rate": float(np.mean([random_baseline_hit_rate(f) for f in folds])),
            "cv_pr_auc": float(np.mean([no_skill_pr_level(f) for f in folds])),
            "holdout_topk_hit_rate": random_baseline_hit_rate(y),
            "holdout_topk_recall": production_k(len(y)) / len(y),
            "holdout_pr_auc": no_skill_pr_level(y),
        }

    return _tracked(
        ctx,
        "baseline_random",
        "baseline",
        "none",
        {"n_folds": N_FOLDS},
        compute,
        tags={"pr_auc_definition": "label prevalence (no-skill PR reference level)"},
    )


def _run_jet(ctx: _Context) -> ExperimentResult:
    """Rule count over five journal entry tests, cutoffs fitted on the fitting entries only."""
    by_entry = ctx.train_lines["posting_id"]

    def score(i: int) -> pd.Series:
        fit_ids, val_ids = ctx.folds[i]
        _, x_val = ctx.fold(i, "RT")
        config = fit_jet_config(ctx.train_lines[by_entry.isin(fit_ids)])
        lines = ctx.train_lines[by_entry.isin(val_ids)]
        return jet_rule_score(x_val, lines, config).astype(float)

    def compute() -> dict:
        cv_hit, cv_pr = cv_metrics(ctx.folds, ctx.y_train, score)
        config = fit_jet_config(ctx.train_lines)
        holdout_scores = jet_rule_score(
            ctx.features("holdout", "RT"), ctx.holdout_lines, config
        ).astype(float)
        return {
            "cv_topk_hit_rate": cv_hit,
            "cv_pr_auc": cv_pr,
            **_holdout_metrics(holdout_scores, ctx.y_holdout),
        }

    return _tracked(ctx, "baseline_jet", "baseline", "RT", {"n_folds": N_FOLDS}, compute)


def _fit_score(
    family: str,
    x_fit: pd.DataFrame,
    y_fit: pd.Series,
    x_score: pd.DataFrame,
    params: dict,
    seed: int,
) -> pd.Series:
    """Fit one configuration and return risk scores indexed like ``x_score``."""
    if family == "iforest":
        values = iforest_scores(x_fit, x_score, params, seed)
    elif family == "lgbm":
        values = lgbm_scores(x_fit, y_fit, x_score, params, seed)
    else:
        raise ValueError(f"unknown model family: {family!r}")
    return pd.Series(values, index=x_score.index)


def _trial(ctx: _Context, family: str, tiers: str, number: int, params: dict) -> dict:
    """Evaluate one configuration by CV in a nested MLflow run."""
    y = ctx.y_train

    def score(i: int) -> pd.Series:
        x_fit, x_val = ctx.fold(i, tiers)
        return _fit_score(family, x_fit, y.loc[x_fit.index], x_val, params, ctx.seed)

    with mlflow.start_run(run_name=f"{family}_{tiers}_trial_{number}", nested=True):
        mlflow.set_tags({**ctx.tags, "leaky": str(is_leaky(tiers)).lower()})
        mlflow.log_params({"trial": number, **params})
        hit, pr_auc = cv_metrics(ctx.folds, y, score)
        mlflow.log_metrics({"cv_topk_hit_rate": hit, "cv_pr_auc": pr_auc})
    return {"number": number, "params": params, "cv_topk_hit_rate": hit, "cv_pr_auc": pr_auc}


def _search(ctx: _Context, family: str, tiers: str, n_trials: int) -> list[dict]:
    """Same budget for both families: ``n_trials`` configurations, each scored by CV.

    LightGBM uses Optuna TPE maximising the mean CV top-K hit rate; the isolation forest
    draws ``n_trials`` distinct configurations of its fixed grid with a seeded RNG.
    """
    if family == "iforest":
        return [
            _trial(ctx, family, tiers, i, p)
            for i, p in enumerate(iforest_configs(n_trials, ctx.seed))
        ]
    trials: list[dict] = []

    def objective(trial: optuna.Trial) -> float:
        trials.append(_trial(ctx, family, tiers, trial.number, suggest_lgbm_params(trial)))
        return trials[-1]["cv_topk_hit_rate"]

    sampler = optuna.samplers.TPESampler(seed=ctx.seed)
    optuna.create_study(direction="maximize", sampler=sampler).optimize(objective, n_trials)
    return trials


def _run_ml(ctx: _Context, family: str, tiers: str, n_trials: int) -> ExperimentResult:
    def compute() -> dict:
        trials = _search(ctx, family, tiers, n_trials)
        # Best configuration by CV hit rate, then CV PR-AUC, then the earliest trial.
        best = max(trials, key=lambda t: (t["cv_topk_hit_rate"], t["cv_pr_auc"], -t["number"]))
        best_params = {f"best_{k}": v for k, v in best["params"].items()}
        mlflow.log_params({"best_trial": best["number"], **best_params})
        # Final evaluation: refit on the whole training part, score the holdout once.
        holdout_scores = _fit_score(
            family,
            ctx.features("train", tiers),
            ctx.y_train,
            ctx.features("holdout", tiers),
            best["params"],
            ctx.seed,
        )
        return {
            "cv_topk_hit_rate": best["cv_topk_hit_rate"],
            "cv_pr_auc": best["cv_pr_auc"],
            **_holdout_metrics(holdout_scores, ctx.y_holdout),
        }

    params = {"n_folds": N_FOLDS, "n_trials": n_trials}
    return _tracked(ctx, f"{family}_{tiers}", family, tiers, params, compute)


def run_experiments(
    train_lines: pd.DataFrame, holdout_lines: pd.DataFrame, n_trials: int, seed: int = 42
) -> dict[str, ExperimentResult]:
    """Run the full matrix into the MLflow experiment ``je-risk-sampling``.

    The tracking location comes from ``MLFLOW_TRACKING_URI``. Returns results keyed by run name.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")
    # Checked before any MLflow run is created, so a too-large budget leaves no partial matrix.
    if n_trials > len(IFOREST_GRID):
        raise ValueError(f"n_trials={n_trials} exceeds the {len(IFOREST_GRID)}-config iforest grid")
    # Checked before any reference is fitted or any run created: a shared entry would sit in
    # both CV selection and the frozen evaluation.
    shared = sorted(set(train_lines["posting_id"]) & set(holdout_lines["posting_id"]))
    if shared:
        raise ValueError(
            f"train and holdout overlap on {len(shared)} posting_id(s), first 5: {shared[:5]}"
        )
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    ctx = _Context(train_lines, holdout_lines, seed)
    mlflow.set_experiment(EXPERIMENT_NAME)
    results = [_run_random(ctx), _run_jet(ctx)]
    results += [_run_ml(ctx, f, t, n_trials) for f in ML_FAMILIES for t in TIER_SETS]
    return {r.name: r for r in results}


def matrix_table(results: dict[str, ExperimentResult]) -> str:
    """Markdown table of the matrix, one row per run."""
    header = (
        "| name | family | tiers | leaky | cv_topk_hit_rate | cv_pr_auc "
        "| holdout_topk_hit_rate | holdout_topk_recall | holdout_pr_auc |"
    )
    rows = [header, "|" + "---|" * 9]
    for r in results.values():
        rows.append(
            f"| {r.name} | {r.family} | {r.tiers} | {str(r.leaky).lower()} "
            f"| {r.cv_topk_hit_rate:.4f} | {r.cv_pr_auc:.4f} | {r.holdout_topk_hit_rate:.4f} "
            f"| {r.holdout_topk_recall:.4f} | {r.holdout_pr_auc:.4f} |"
        )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the training experiment matrix.")
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "jerisk")
    args = parser.parse_args(argv)

    os.environ.setdefault("MLFLOW_TRACKING_URI", LOCAL_TRACKING_URI)
    if os.environ["MLFLOW_TRACKING_URI"] == LOCAL_TRACKING_URI:
        local = Path("mlruns-local")
        local.mkdir(exist_ok=True)
        if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
            mlflow.create_experiment(
                EXPERIMENT_NAME, artifact_location=(local / "artifacts").resolve().as_uri()
            )

    lines_2023, _ = split_by_year(load_ledger(fetch_dib(args.cache_dir)))
    train, holdout, _ = holdout_split(lines_2023)  # frozen holdout, fixed seed
    results = run_experiments(train, holdout, n_trials=args.n_trials, seed=args.seed)
    print(matrix_table(results))
    print(f"\nSelected model (CV only, non-leaky): {select_best(results).name}")


if __name__ == "__main__":
    main()
