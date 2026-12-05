"""Training experiment matrix tracked in MLflow, with model selection by cross-validation.

Matrix: ``baseline_random``, ``baseline_jet`` and ``{iforest, lgbm} x {R, RT, RTJ}``. Tuning and
selection use 5-fold stratified CV inside the training part only; the frozen holdout is scored
once per run, after tuning, for the final report.

``training_flow`` (a Prefect flow) runs the matrix, packages the selected configuration as a
``RiskModel``, registers it as ``je-risk`` with its reference bundle and applies the promotion
gate to alias ``production``.

Run on the full DIB data with ``python -m jerisk.training.flow --n-trials N``; add
``--register`` to run ``training_flow`` instead of the bare matrix.
"""

import argparse
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import mlflow
import numpy as np
import optuna
import pandas as pd
import sqlalchemy as sa
from prefect import flow
from prefect.states import Failed, State
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from jerisk.baselines.jet import fit_jet_config, jet_rule_score
from jerisk.data.download import fetch_dib, load_ledger
from jerisk.data.schema import validate_ledger
from jerisk.data.split import entry_ids_hash, holdout_split, split_by_year
from jerisk.evaluation.topk import (
    production_k,
    random_baseline_hit_rate,
    topk_hit_rate,
    topk_recall,
)
from jerisk.features.build import ReferenceStats, build_entry_features, entry_labels, fit_reference
from jerisk.monitoring.metrics import to_utc
from jerisk.monitoring.rules import (
    CLAIMED_AT_TAG,
    EVENT_TAG,
    TRAINED,
    TRAINING,
    NoReleasedLabels,
    RetrainingEventNotClaimed,
    RetrainingEventRefused,
    claim_stamp,
    confirm_ownership,
    mark_failed,
    mark_trained,
    read_event,
    refusal_code,
    release_ownership,
    released_training_lines,
    take_ownership,
)
from jerisk.registry import build_reference_bundle, register_and_promote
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
from jerisk.training.risk_model import fit_risk_model

logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "je-risk-sampling"
N_FOLDS = 5
TIER_SETS: tuple[str, ...] = ("R", "RT", "RTJ")
LOCAL_TRACKING_URI = "sqlite:///mlruns-local/mlflow.db"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "jerisk"
SEED = 42
# Retraining (Task 9b): reads of the released labels tried at most this many times after a
# transient error, waiting READ_BACKOFF_SEC * attempt between tries.
READ_ATTEMPTS = 3
READ_BACKOFF_SEC = 1.0
# The worker's clock for claim expiry and its event timestamps: None is the database clock
# (``jerisk.monitoring.rules.reference_time``); tests set a fixed clock.
RETRAINING_CLOCK: Callable[[], datetime] | None = None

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

    def __init__(
        self,
        train_lines: pd.DataFrame,
        holdout_lines: pd.DataFrame,
        seed: int,
        run_tags: dict | None = None,
    ):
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
            **(run_tags or {}),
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
    train_lines: pd.DataFrame,
    holdout_lines: pd.DataFrame,
    n_trials: int,
    seed: int = 42,
    tier_sets: tuple[str, ...] = TIER_SETS,
    baselines: bool = True,
    run_tags: dict | None = None,
) -> dict[str, ExperimentResult]:
    """Run the full matrix into the MLflow experiment ``je-risk-sampling``.

    The tracking location comes from ``MLFLOW_TRACKING_URI``. Returns results keyed by run name.
    ``tier_sets`` and ``baselines`` select part of the matrix (default: all of it), so callers
    can train different tier sets on different training parts; ``run_tags`` are added to every
    run of this call.
    """
    unknown = set(tier_sets) - set(TIER_SETS)
    if unknown:
        raise ValueError(f"unknown tier sets: {sorted(unknown)}")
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
    ctx = _Context(train_lines, holdout_lines, seed, run_tags)
    mlflow.set_experiment(EXPERIMENT_NAME)
    results = [_run_random(ctx), _run_jet(ctx)] if baselines else []
    results += [_run_ml(ctx, f, t, n_trials) for f in ML_FAMILIES for t in tier_sets]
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


def _parse_param(text: str):
    """Inverse of MLflow's ``str()`` on a logged parameter: int, then float, else the string.

    A value written with a decimal point stays a float ("1.0" -> 1.0): for ``max_samples`` an
    int means a sample count and a float a fraction.
    """
    for convert in (int, float):
        try:
            return convert(text)
        except ValueError:
            continue
    return text


def best_params(run_id: str) -> dict:
    """Configuration chosen by a Task 4a ML run, read back from its ``best_*`` parameters."""
    logged = mlflow.MlflowClient().get_run(run_id).data.params
    prefix = "best_"
    chosen = {
        k.removeprefix(prefix): _parse_param(v)
        for k, v in logged.items()
        if k.startswith(prefix) and k != "best_trial"
    }
    if not chosen:
        raise ValueError(f"run {run_id} has no best_* parameters")
    return chosen


def audited_training_lines(
    extra: pd.DataFrame, train_lines: pd.DataFrame, holdout_lines: pd.DataFrame
) -> pd.DataFrame:
    """Audited lines accepted for training, or an exception.

    ``validate_ledger(mode="training")`` must pass; its ``DataValidationError`` propagates with
    its code. Ledger alerts (``ledger_alerts``) never reject. No entry may reuse a ``posting_id``
    of the training part or the frozen holdout, so the holdout and its hash stay identical.
    Posting years are bounded by ``validate_ledger`` (2023-2024). Audited 2024 entries are
    training data: they are DIB 2024 entries replayed by the simulator, so their ``posting_id``
    also appears in the loaded 2024 lines by design, and retraining on released ground truth is
    how audited data enters training (Task 9b).
    """
    validate_ledger(extra, mode="training")
    taken = set(train_lines["posting_id"]) | set(holdout_lines["posting_id"])
    reused = sorted(set(extra["posting_id"]) & taken)
    if reused:
        raise ValueError(
            f"extra audited lines reuse {len(reused)} posting_id(s) of the training part or the "
            f"frozen holdout, first 5: {reused[:5]}"
        )
    return extra


@dataclass(frozen=True)
class TrainingOutcome:
    version: str  # registered version of ``je-risk``
    run_id: str  # selected Task 4a run that carries the model and its reference bundle
    promoted: bool
    reason: str
    training_ids: frozenset[str]  # entries of the training part


@flow(name="training_flow")
def training_flow(
    data_path: Path | None = None,
    extra_audited_lines: pd.DataFrame | None = None,
    n_trials: int = 20,
    retraining_event_id: int | None = None,
    claimed_at: datetime | None = None,
    attempt: int = 1,
) -> TrainingOutcome | State:
    """Matrix, selection, packaging, registration and promotion, in one Prefect flow.

    ``data_path`` is a DIB ledger CSV; when None the checksum-verified download is used.
    ``extra_audited_lines`` are audited ledger lines (see ``audited_training_lines``). They
    join the training part of the R and RT tier sets only. The J tier sets train without them
    (extras carry no JET flags), and the two baselines are fixed 2023 reference points that
    never receive them. The frozen holdout never changes. Every top-level run is tagged
    ``training_lines`` and ``extra_audited_entries`` (0 where extras are not used), and runs
    that used them also ``extra_audited_data_sha``. The tracking location comes from
    ``MLFLOW_TRACKING_URI``.

    ``retraining_event_id``, ``claimed_at`` and ``attempt`` (Task 9b, set by the monitoring
    flow through the ``training`` deployment; deployment parameters are JSON, so
    ``claimed_at`` arrives as an ISO string) name one attempt of a row of ``retraining_events``
    in ``JERISK_DATABASE_URL``; see ``_retrain``.

    Single writer: run one ``training_flow`` per registered model at a time (see
    ``register_and_promote``).
    """
    if retraining_event_id is None:
        return _train(data_path, extra_audited_lines, n_trials)
    if extra_audited_lines is not None:
        raise ValueError("pass extra_audited_lines or retraining_event_id, not both")
    if claimed_at is None:
        raise ValueError("retraining_event_id needs its claimed_at")
    engine = sa.create_engine(os.environ["JERISK_DATABASE_URL"], pool_pre_ping=True)
    try:
        return _retrain(engine, retraining_event_id, claimed_at, attempt, data_path, n_trials)
    except _WorkerDisposition as failure:
        return Failed(name=failure.code, data=failure.error)
    finally:
        engine.dispose()


class _WorkerDisposition(Exception):
    """A permanent worker outcome to publish in Prefect independently of PostgreSQL."""

    def __init__(self, code: str, error: Exception):
        super().__init__(code)
        self.code = code
        self.error = error


def _current_flow_run_id() -> str | None:
    """This Prefect flow run's id (``prefect.runtime.flow_run.id``), None outside a run."""
    from prefect.runtime import flow_run

    return flow_run.id


def _retrain(
    engine: sa.Engine,
    event_id: int,
    claimed_at: datetime,
    attempt: int,
    data_path: Path | None,
    n_trials: int,
    *,
    flow_run_id: str | None = None,
) -> TrainingOutcome:
    """Train one attempt of a retraining event on the lines released by its claim, and record
    the outcome on it.

    Ownership: before reading any data, the worker takes the event in one conditional UPDATE
    (``take_ownership``: ``claimed`` or ``submitted``, this ``claimed_at`` and ``attempt``,
    attempt not expired) and becomes ``training`` with its own flow run id. Otherwise it trains
    nothing and raises ``RetrainingEventRefused`` with the literal code ``refusal_code``
    returns (``retraining_event_invalid``, ``retraining_event_already_started``,
    ``retraining_event_superseded``, ``claim_expired``).

    Data: the extra audited lines are the stored entries whose labels were released by
    ``claimed_at`` (``released_training_lines``). A transient read error is retried up to
    ``READ_ATTEMPTS`` times; if it persists, the event goes back to ``submitted``
    (``release_ownership``) and the error is raised, so the monitoring flow resubmits the next
    attempt with the same cutoff. A permanent read error marks the event ``failed`` with
    ``training_failed``. No released label: ``failed`` with ``no_released_labels`` and
    ``NoReleasedLabels``.

    Registration: once the matrix has selected its run, and again just before registration
    (``guard(..., final=True)``), the worker checks it still owns the event and records the
    MLflow run on it (``confirm_ownership``; the last check also stamps ``registering_at``); if
    not, nothing is registered and ``retraining_event_superseded`` is raised. The run and the
    registered version are tagged ``retraining_event_id`` and ``retraining_claimed_at``, so the
    monitoring flow can find the version if the final write is lost.

    Training errors, all re-raised:

    - before the last check, a transient error (``_is_transient``) gives the event back
      (``release_ownership``), so the monitoring flow resubmits the next attempt (also when
      that release is lost: ``registering_at`` is still empty); any other error marks it
      ``failed`` with ``training_failed``;
    - once the last check has passed, a version may already be registered, so the event is
      left ``training`` whatever the error: the monitoring flow records ``trained`` from the
      tagged version, or ``training_lost`` when there is none.

    Outcome: ``trained`` with the run, the new version and whether it was promoted, written
    once and retried once after a transient error. If that write still fails, the error is
    raised and the monitoring flow records the outcome from MLflow later. If the event left
    ``training`` meanwhile and was not trained by this run, ``RetrainingEventNotClaimed``
    (``retraining_event_not_claimed``) is raised.
    """
    # Imported here: jerisk.monitoring.flow imports this module.
    from jerisk.monitoring.flow import _is_transient, write_retrying_once

    clock = RETRAINING_CLOCK
    claimed_at = to_utc(claimed_at)
    own = flow_run_id or _current_flow_run_id()
    if own is None:
        raise ValueError("a retraining run needs its Prefect flow run id")
    with engine.begin() as conn:
        owned = take_ownership(conn, event_id, claimed_at, attempt, own, clock=clock)
    if not owned:
        with engine.begin() as conn:
            code = refusal_code(conn, event_id, claimed_at, attempt, clock=clock)
        logger.warning("retraining event %d attempt %d refused: %s", event_id, attempt, code)
        raise RetrainingEventRefused(event_id, code)

    def write(change: Callable[[sa.Connection], bool], what: str) -> None:
        """A state change; a failure to write it is logged, never raised, so the error that
        ended training stays the one the run reports."""
        try:
            write_retrying_once(engine, change)
        except Exception:
            logger.exception(
                "retraining event %d could not be %s; it stays training until reconciled",
                event_id,
                what,
            )

    def fail(code: str) -> None:
        write(
            lambda conn: mark_failed(
                conn, event_id, code, states=(TRAINING,), flow_run_id=own, clock=clock
            ),
            f"marked failed ({code})",
        )

    for read in range(1, READ_ATTEMPTS + 1):
        try:
            with engine.connect() as conn:
                extra = released_training_lines(conn, claimed_at)
            break
        except Exception as exc:
            if not _is_transient(exc):
                fail("training_failed")
                raise _WorkerDisposition("training_failed", exc) from exc
            if read == READ_ATTEMPTS:
                logger.warning("retraining event %d: released labels unreadable", event_id)
                write(lambda conn: release_ownership(conn, event_id, own), "released")
                raise
            logger.warning("retraining event %d: label read failed, retrying", event_id)
            time.sleep(READ_BACKOFF_SEC * read)
    if extra.empty:
        fail("no_released_labels")
        raise _WorkerDisposition("no_released_labels", NoReleasedLabels(event_id))

    registering = False  # set once the last check before registration has passed

    def guard(run_id: str, *, final: bool = False) -> None:
        nonlocal registering
        confirmed = write_retrying_once(
            engine,
            lambda conn: confirm_ownership(conn, event_id, own, run_id, final=final, clock=clock),
        )
        if not confirmed:
            logger.warning("retraining event %d: ownership lost, not registering", event_id)
            raise RetrainingEventRefused(event_id, "retraining_event_superseded")
        if final:
            registering = True

    tags = {EVENT_TAG: str(event_id), CLAIMED_AT_TAG: claim_stamp(claimed_at)}
    try:
        outcome = _train(data_path, extra, n_trials, guard=guard, version_tags=tags)
    except RetrainingEventRefused:
        raise
    except Exception as exc:
        if registering:
            logger.exception(
                "retraining event %d failed during registration; it stays training and the "
                "monitoring flow settles it from the registry",
                event_id,
            )
        elif _is_transient(exc):
            logger.warning("retraining event %d: transient training error", event_id)
            write(lambda conn: release_ownership(conn, event_id, own), "released")
        else:
            fail("training_failed")
            raise _WorkerDisposition("training_failed", exc) from exc
        raise
    logger.info(
        "retraining event %d trained: run_id=%s version=%s promoted=%s",
        event_id,
        outcome.run_id,
        outcome.version,
        outcome.promoted,
    )
    recorded = write_retrying_once(
        engine,
        lambda conn: mark_trained(
            conn,
            event_id,
            flow_run_id=own,
            run_id=outcome.run_id,
            new_version=outcome.version,
            promoted=outcome.promoted,
            clock=clock,
        ),
    )
    if not recorded:
        # A retried write finds the event already trained when the first attempt committed
        # but its reply was lost; that outcome is this run's, so it is accepted.
        with engine.connect() as conn:
            current = read_event(conn, event_id)
        if (
            current is not None
            and current.state == TRAINED
            and current.run_id == outcome.run_id
            and current.new_version == outcome.version
            and current.promoted == outcome.promoted
        ):
            logger.info(
                "retraining event %d was already recorded as trained by this run (run_id=%s)",
                event_id,
                outcome.run_id,
            )
            return outcome
        logger.error(
            "retraining event %d left 'training' before its outcome was recorded "
            "(run_id=%s version=%s)",
            event_id,
            outcome.run_id,
            outcome.version,
        )
        raise RetrainingEventNotClaimed(event_id)
    return outcome


def _train(
    data_path: Path | None,
    extra_audited_lines: pd.DataFrame | None,
    n_trials: int,
    *,
    guard: Callable[[str], None] | None = None,
    version_tags: dict[str, str] | None = None,
) -> TrainingOutcome:
    """The matrix, the final fit, registration and the gate.

    ``guard(run_id)``, when given, is called once the selected run is known and again, as
    ``guard(run_id, final=True)``, just before registration; it raises to stop before anything
    is registered. ``version_tags`` are
    set on the selected run as soon as it is known and on the registered version at creation.
    """
    lines = load_ledger(data_path if data_path is not None else fetch_dib(DEFAULT_CACHE_DIR))
    train, holdout, _ = holdout_split(split_by_year(lines)[0])  # frozen holdout, fixed seed
    base_tags = {"training_lines": "2023 training part", "extra_audited_entries": "0"}
    if extra_audited_lines is None:
        fit_lines = train
        results = run_experiments(train, holdout, n_trials=n_trials, seed=SEED, run_tags=base_tags)
    else:
        extra = audited_training_lines(extra_audited_lines, train, holdout)
        fit_lines = pd.concat([train, extra], ignore_index=True)
        extra_tags = {
            "training_lines": "2023 training part + extra audited lines",
            "extra_audited_entries": str(extra["posting_id"].nunique()),
            "extra_audited_data_sha": data_sha(extra),
        }
        non_j = tuple(t for t in TIER_SETS if not is_leaky(t))
        j_sets = tuple(t for t in TIER_SETS if is_leaky(t))
        # Baselines and J tier sets: the 2023 training part only.
        results = run_experiments(
            train, holdout, n_trials=n_trials, seed=SEED, tier_sets=j_sets, run_tags=base_tags
        )
        results |= run_experiments(
            fit_lines,
            holdout,
            n_trials=n_trials,
            seed=SEED,
            tier_sets=non_j,
            baselines=False,
            run_tags=extra_tags,
        )
    best = select_best(results)
    if guard is not None:
        guard(best.run_id)
    if version_tags:
        client = mlflow.MlflowClient()
        for key, value in version_tags.items():
            client.set_tag(best.run_id, key, value)
    # The audit trail of what entered training, on the run that carries the model and logged
    # before registration, so every registered version has it.
    mlflow.MlflowClient().log_dict(
        best.run_id,
        {
            "training_ids": sorted(set(fit_lines["posting_id"])),
            "extra_audited_ids": (
                [] if extra_audited_lines is None else sorted(set(extra["posting_id"]))
            ),
        },
        "training_ids.json",
    )
    model = fit_risk_model(fit_lines, best.family, best.tiers, best_params(best.run_id), SEED)
    bundle = build_reference_bundle(fit_lines, holdout, model)
    random_rate = results["baseline_random"].holdout_topk_hit_rate
    if guard is not None:
        guard(best.run_id, final=True)
    version, promoted, reason = register_and_promote(
        best.run_id, model, bundle, holdout, random_rate, version_tags=version_tags
    )
    return TrainingOutcome(
        version=version,
        run_id=best.run_id,
        promoted=promoted,
        reason=reason,
        training_ids=frozenset(fit_lines["posting_id"]),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the training experiment matrix.")
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--register",
        action="store_true",
        help="run training_flow (matrix, packaging, registry, promotion); uses seed 42",
    )
    args = parser.parse_args(argv)

    os.environ.setdefault("MLFLOW_TRACKING_URI", LOCAL_TRACKING_URI)
    if os.environ["MLFLOW_TRACKING_URI"] == LOCAL_TRACKING_URI:
        local = Path("mlruns-local")
        local.mkdir(exist_ok=True)
        if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
            mlflow.create_experiment(
                EXPERIMENT_NAME, artifact_location=(local / "artifacts").resolve().as_uri()
            )

    if args.register:
        if args.seed != SEED:
            parser.error(f"--register always uses seed {SEED}")
        outcome = training_flow(fetch_dib(args.cache_dir), n_trials=args.n_trials)
        print(
            f"version={outcome.version} run_id={outcome.run_id} promoted={outcome.promoted} "
            f"reason={outcome.reason!r} training_entries={len(outcome.training_ids)}"
        )
        return

    lines_2023, _ = split_by_year(load_ledger(fetch_dib(args.cache_dir)))
    train, holdout, _ = holdout_split(lines_2023)  # frozen holdout, fixed seed
    results = run_experiments(train, holdout, n_trials=args.n_trials, seed=args.seed)
    print(matrix_table(results))
    print(f"\nSelected model (CV only, non-leaky): {select_best(results).name}")


if __name__ == "__main__":
    main()
