"""The packaged risk model: raw ledger lines in, one risk score per entry out.

``RiskModel`` is an MLflow pyfunc model. It bundles the reference statistics, the feature tiers,
the fitted estimator and, for the isolation forest, the min-max bounds used to map raw anomaly
scores to [0, 1]. Consumers only call ``predict``.
"""

import mlflow.pyfunc
import numpy as np
import pandas as pd

from jerisk.data.schema import TRAINING_COLUMNS
from jerisk.features.build import (
    ReferenceStats,
    build_entry_features,
    entry_labels,
    fit_reference,
)
from jerisk.training.models import make_iforest, make_lgbm

SERVABLE_TIERS = frozenset({"R", "T"})


def _check_tiers(tiers: str) -> None:
    if "J" in tiers:
        raise ValueError(
            f"tier J is never packaged (it holds the dataset's own JET flags): {tiers}"
        )
    if not tiers or set(tiers) - SERVABLE_TIERS:
        raise ValueError(f"expected servable tiers among {sorted(SERVABLE_TIERS)}, got {tiers!r}")


class RiskModel(mlflow.pyfunc.PythonModel):
    """Scores journal entries from their raw lines.

    Input: ledger lines with the ``TRAINING_COLUMNS`` names (other columns are ignored).
    Output: a DataFrame with columns ``posting_id`` and ``score`` in [0, 1], one row per entry,
    sorted by ``posting_id``.

    Scores: LightGBM gives the positive-class probability. The isolation forest gives
    ``-score_samples`` min-max scaled with bounds taken on the training part, then clipped to
    [0, 1]; clipping can tie entries that fall outside the training range.
    """

    def __init__(
        self,
        family: str,
        tiers: str,
        reference_json: str,
        estimator,
        feature_columns: list[str],
        bounds: tuple[float, float] | None = None,
    ):
        _check_tiers(tiers)
        if family not in ("iforest", "lgbm"):
            raise ValueError(f"unknown model family: {family!r}")
        if family == "iforest" and (bounds is None or not bounds[1] > bounds[0]):
            raise ValueError(f"isolation forest needs increasing min-max bounds, got {bounds}")
        self.family = family
        self.tiers = tiers
        self.reference_json = reference_json
        self.estimator = estimator
        self.feature_columns = list(feature_columns)
        self.bounds = bounds

    @property
    def reference(self) -> ReferenceStats:
        return ReferenceStats.from_json(self.reference_json)

    def features(self, lines: pd.DataFrame) -> pd.DataFrame:
        """Entry features of the packaged tiers, in the training column order."""
        missing = [c for c in TRAINING_COLUMNS if c not in lines.columns]
        if missing:
            raise ValueError(f"missing required columns: {missing}")
        x = build_entry_features(lines[list(TRAINING_COLUMNS)], self.reference, set(self.tiers))
        if list(x.columns) != self.feature_columns:
            raise ValueError("feature columns differ from the ones the model was trained on")
        return x

    def raw_scores(self, x: pd.DataFrame) -> np.ndarray:
        if self.family == "lgbm":
            return self.estimator.predict_proba(x)[:, 1]
        return -self.estimator.score_samples(x)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        x = self.features(model_input)
        raw = self.raw_scores(x)
        if self.family == "iforest":
            low, high = self.bounds
            raw = np.clip((raw - low) / (high - low), 0.0, 1.0)
        return pd.DataFrame({"posting_id": x.index.to_numpy(), "score": raw.astype(float)})


def fit_risk_model(
    train_lines: pd.DataFrame,
    family: str,
    tiers: str,
    params: dict,
    seed: int,
) -> RiskModel:
    """Fit one configuration on the whole training part, exactly as Task 4a's final refit.

    Same reference statistics (fitted on ``train_lines``), same feature rows and order, same
    estimator factory and seed, so the packaged model scores the holdout as the selected run did.
    """
    _check_tiers(tiers)
    ref = fit_reference(train_lines)
    labels = entry_labels(train_lines)
    x = build_entry_features(train_lines, ref, set(tiers)).loc[labels.index]
    bounds = None
    if family == "lgbm":
        estimator = make_lgbm(params, seed)
        estimator.fit(x, labels)
    elif family == "iforest":
        estimator = make_iforest(params, seed)
        estimator.fit(x)
        train_scores = -estimator.score_samples(x)
        bounds = (float(train_scores.min()), float(train_scores.max()))
    else:
        raise ValueError(f"unknown model family: {family!r}")
    return RiskModel(family, tiers, ref.to_json(), estimator, list(x.columns), bounds)
