"""Model families, their search spaces, experiment results and model selection."""

import hashlib
import itertools
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

ML_FAMILIES: tuple[str, ...] = ("iforest", "lgbm")


@dataclass(frozen=True)
class ExperimentResult:
    """Summary of one top-level experiment run.

    ``cv_*`` metrics come from cross-validation inside the training part and are the only ones
    used for tuning and selection. ``holdout_*`` metrics come from a single final evaluation on
    the frozen holdout.
    """

    name: str
    family: str
    tiers: str
    run_id: str
    leaky: bool
    cv_topk_hit_rate: float
    holdout_topk_hit_rate: float
    holdout_topk_recall: float
    holdout_pr_auc: float
    cv_pr_auc: float


def select_best(results: dict[str, ExperimentResult]) -> ExperimentResult:
    """Best non-leaky ML run by CV top-K hit rate, ties broken by CV PR-AUC.

    Baselines and leaky runs are excluded. Holdout metrics are never read here, so the holdout
    cannot influence selection.
    """
    candidates = [r for r in results.values() if not r.leaky and r.family in ML_FAMILIES]
    if not candidates:
        raise ValueError("no non-leaky ML run to select from")
    return max(candidates, key=lambda r: (r.cv_topk_hit_rate, r.cv_pr_auc))


def data_sha(lines: pd.DataFrame) -> str:
    """SHA-256 of ledger lines in a canonical order, independent of row and column order.

    Columns are taken in name order and rows sorted by ``posting_id`` and then by every other
    column, so identical content always hashes the same. The index is excluded.
    """
    columns = sorted(lines.columns)
    others = [c for c in columns if c != "posting_id"]
    canonical = lines[columns].sort_values(["posting_id", *others], kind="mergesort")
    row_hashes = pd.util.hash_pandas_object(canonical, index=False).to_numpy()
    digest = hashlib.sha256(",".join(columns).encode("utf-8"))
    digest.update(row_hashes.tobytes())
    return digest.hexdigest()


# Isolation forest grid: only settings that change the ``score_samples`` ranking. ``contamination``
# is fixed at "auto" because it only sets the ``predict`` threshold, never the ranking; it is kept
# in each configuration so the full sklearn setting is logged. ``max_samples`` is "auto" or a
# fraction, so it never exceeds a fold size. 4 x 4 x 3 = 48 configurations.
IFOREST_GRID: tuple[dict, ...] = tuple(
    {"n_estimators": n, "max_samples": m, "max_features": f, "contamination": "auto"}
    for n, m, f in itertools.product(
        (50, 100, 200, 400), ("auto", 0.25, 0.5, 1.0), (0.5, 0.75, 1.0)
    )
)


def iforest_configs(n_trials: int, seed: int) -> list[dict]:
    """``n_trials`` distinct grid configurations drawn without replacement by a seeded RNG.

    The same seed always draws the same configurations in the same order; the draw spans the
    whole grid rather than its first rows. Raises if the budget exceeds the grid size.
    """
    if n_trials > len(IFOREST_GRID):
        raise ValueError(f"n_trials={n_trials} exceeds the {len(IFOREST_GRID)}-config grid")
    picks = np.random.default_rng(seed).choice(len(IFOREST_GRID), size=n_trials, replace=False)
    return [dict(IFOREST_GRID[i]) for i in picks]


def make_iforest(params: dict, seed: int) -> IsolationForest:
    """Unfitted isolation forest for one configuration; shared by experiments and packaging."""
    return IsolationForest(**params, random_state=seed)


def make_lgbm(params: dict, seed: int) -> lgb.LGBMClassifier:
    """Unfitted LightGBM classifier for one configuration; shared by experiments and packaging."""
    return lgb.LGBMClassifier(
        **params,
        objective="binary",
        random_state=seed,
        deterministic=True,
        force_row_wise=True,
        n_jobs=1,
        verbose=-1,
    )


def iforest_scores(
    x_fit: pd.DataFrame, x_score: pd.DataFrame, params: dict, seed: int
) -> np.ndarray:
    """Unsupervised: fit on features without labels; risk score is ``-score_samples``."""
    model = make_iforest(params, seed)
    model.fit(x_fit)
    return -model.score_samples(x_score)


def suggest_lgbm_params(trial) -> dict:
    """Optuna search space for LightGBM."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 400),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 4, 63),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


def lgbm_scores(
    x_fit: pd.DataFrame, y_fit: pd.Series, x_score: pd.DataFrame, params: dict, seed: int
) -> np.ndarray:
    """Supervised: fit on labelled entries; risk score is the positive-class probability."""
    model = make_lgbm(params, seed)
    model.fit(x_fit, y_fit)
    return model.predict_proba(x_score)[:, 1]
