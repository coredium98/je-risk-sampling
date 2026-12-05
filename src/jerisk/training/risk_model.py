"""The packaged risk model: raw ledger lines in, one risk score per entry out.

``RiskModel`` is an MLflow pyfunc model. It bundles the reference statistics, the feature tiers,
the fitted estimator and, for the isolation forest, the min-max bounds used to map raw anomaly
scores to [0, 1]. Consumers call ``predict`` for scores and, for one entry at a time,
``score_with_features`` and then ``explain_features`` when one captured feature row must supply
both a score and its selected upward factors.
"""

import re
from typing import NamedTuple

import mlflow.pyfunc
import numpy as np
import pandas as pd

from jerisk.data.schema import TRAINING_COLUMNS
from jerisk.features.build import (
    ReferenceStats,
    build_entry_features,
    entry_labels,
    fit_reference,
    indicator_columns,
)
from jerisk.features.labels import feature_label
from jerisk.training.models import make_iforest, make_lgbm

SERVABLE_TIERS = frozenset({"R", "T"})


class EntryExplanation(NamedTuple):
    """Public factors for one entry and whether a private top factor was withheld."""

    factors: list[dict] | None
    user_factors_withheld: bool


def _check_tiers(tiers: str) -> None:
    if "J" in tiers:
        raise ValueError(
            f"tier J is never packaged (it holds the dataset's own JET flags): {tiers}"
        )
    if not tiers or set(tiers) - SERVABLE_TIERS:
        raise ValueError(f"expected servable tiers among {sorted(SERVABLE_TIERS)}, got {tiers!r}")


DATE_COLUMNS = ("posting_date", "document_date", "entered_date")
CD_FLAGS = frozenset({"D", "C"})
MAX_ACCOUNT = 10**12
ACCOUNT_PATTERN = re.compile(r"[0-9]+")


def _bad(column: str, problem: str) -> ValueError:
    return ValueError(f"column {column!r}: {problem}")


def _dates(column: str, values: pd.Series) -> pd.Series:
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        raise _bad(column, "expected timezone-naive dates")
    try:
        parsed = pd.to_datetime(values, errors="raise", format="ISO8601")
    except (ValueError, TypeError) as exc:
        raise _bad(column, f"expected datetimes or ISO 8601 strings ({exc})") from exc
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        raise _bad(column, "expected timezone-naive dates")
    if parsed.isna().any():
        raise _bad(column, "missing dates")
    return parsed


def _reject_booleans(column: str, values: pd.Series) -> None:
    """Booleans are rejected by dtype and by value (a ``True`` in an object column is not 1)."""
    if pd.api.types.is_bool_dtype(values) or (
        values.dtype == object and values.map(lambda v: isinstance(v, bool | np.bool_)).any()
    ):
        raise _bad(column, "expected numbers, got booleans")


def _numbers(column: str, values: pd.Series) -> pd.Series:
    _reject_booleans(column, values)
    try:
        parsed = pd.to_numeric(values, errors="raise")
    except (ValueError, TypeError) as exc:
        raise _bad(column, f"expected numbers ({exc})") from exc
    parsed = parsed.astype("float64")
    if not np.isfinite(parsed.to_numpy()).all():
        raise _bad(column, "expected finite numbers, got a missing or infinite value")
    return parsed


def _account(value) -> int:
    """One account number, parsed without loss: no detour through float for strings.

    Booleans are rejected beforehand by ``_reject_booleans``.
    """
    if isinstance(value, int | np.integer):
        number = int(value)
    elif isinstance(value, float | np.floating):
        if not (np.isfinite(value) and float(value).is_integer() and abs(value) < 2**53):
            raise ValueError(f"expected an integer account number, got {value!r}")
        number = int(value)
    elif isinstance(value, str) and ACCOUNT_PATTERN.fullmatch(value):
        number = int(value)
    else:
        raise ValueError(f"expected an integer account number, got {value!r}")
    if not 0 < number < MAX_ACCOUNT:
        raise ValueError(f"expected an account number in (0, {MAX_ACCOUNT}), got {number}")
    return number


def _accounts(values: pd.Series) -> pd.Series:
    _reject_booleans("gl_account", values)
    if pd.api.types.is_integer_dtype(values) and not pd.api.types.is_bool_dtype(values):
        numbers = values.astype("int64")
        if not ((numbers > 0) & (numbers < MAX_ACCOUNT)).all():
            raise _bad("gl_account", f"expected account numbers in (0, {MAX_ACCOUNT})")
        return numbers
    try:
        return pd.Series([_account(v) for v in values], index=values.index, dtype="int64")
    except ValueError as exc:
        raise _bad("gl_account", str(exc)) from exc


def coerce_lines(lines: pd.DataFrame) -> pd.DataFrame:
    """The ``TRAINING_COLUMNS`` of ``lines`` with the types the features were trained on.

    Dates accept datetimes or ISO 8601 strings and must be timezone-naive. ``gl_account`` must be
    an integer in (0, 10**12): integers, integral floats below 2**53 and digit strings such as
    "1000" are accepted, strings are parsed exactly (never through float). ``amount`` and
    ``tax_rate`` must be finite numbers (numeric strings are coerced). Booleans are rejected in
    every numeric column, by dtype or by value. ``cd_flag`` must be "D" or "C". Other
    columns are ignored. Every error is a ``ValueError`` naming its column. This is the scoring
    input contract only; ledger validation for training data is ``validate_ledger`` (Task 1b).
    """
    missing = [c for c in TRAINING_COLUMNS if c not in lines.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    out = lines[list(TRAINING_COLUMNS)].copy()
    for column in DATE_COLUMNS:
        out[column] = _dates(column, out[column])
    out["gl_account"] = _accounts(out["gl_account"])
    for column in ("amount", "tax_rate"):
        out[column] = _numbers(column, out[column])
    if not out["cd_flag"].isin(CD_FLAGS).all():
        raise _bad("cd_flag", f"expected one of {sorted(CD_FLAGS)}")
    return out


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
        x = build_entry_features(coerce_lines(lines), self.reference, set(self.tiers))
        if list(x.columns) != self.feature_columns:
            raise ValueError("feature columns differ from the ones the model was trained on")
        return x

    def raw_scores(self, x: pd.DataFrame) -> np.ndarray:
        if self.family == "lgbm":
            return self.estimator.predict_proba(x)[:, 1]
        return -self.estimator.score_samples(x)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        if model_input.empty:
            coerce_lines(model_input)  # still reject missing columns
            return pd.DataFrame({"posting_id": pd.Series(dtype=object), "score": []})
        x = self.features(model_input)
        return self._score_features(x)

    def _score_features(self, x):
        raw = self.raw_scores(x)
        if self.family == "iforest":
            low, high = self.bounds
            raw = np.clip((raw - low) / (high - low), 0.0, 1.0)
        return pd.DataFrame({"posting_id": x.index.to_numpy(), "score": raw.astype(float)})

    def explain(self, lines: pd.DataFrame, top: int = 3) -> dict[str, EntryExplanation]:
        """For each entry, the ``top`` features that raised its score, by posting ID.

        LightGBM: native TreeSHAP (``pred_contrib``, the algorithm of shap's TreeExplainer), in
        the model's log-odds space; the bias column is dropped. Only strictly positive
        contributions are kept, largest first (ties by feature name). Each item is
        ``{"feature", "label", "indicator", "value", "contribution"}``; ``value`` is an int for the 0/1
        indicator columns and a float otherwise. An entry with no displayable upward factor maps to ``[]``.

        Isolation forest: every entry has ``factors=None`` (no explanation for this model),
        which is not the same as ``[]``. ``predict`` is unchanged and pays no SHAP cost.
        """
        self._validate_explanation_top(top)
        if lines.empty:
            coerce_lines(lines)  # still reject missing columns
            return {}
        x = self.features(lines)
        return self.explain_features(x, top)

    def score_with_features(self, lines: pd.DataFrame):
        """Return scores alongside the exact features used, for subsequent attribution."""
        x = self.features(lines)
        return self._score_features(x), x

    @staticmethod
    def _validate_explanation_top(top: int) -> None:
        if isinstance(top, bool) or not isinstance(top, int) or top < 1:
            raise ValueError(f"top must be a positive integer, got {top!r}")

    def explain_features(self, x, top=3):
        """Explain captured entry features without recomputing them.

        LightGBM returns at most ``top`` strictly positive native TreeSHAP factors, ordered by
        contribution then feature name. Private training-user columns and absent account/user
        indicators are removed before displayable factors are ranked. ``user_factors_withheld``
        is true only when a private training-user column would otherwise have ranked in the raw
        top list. Isolation Forest returns ``factors=None``. ``top`` must be a positive integer.
        """
        self._validate_explanation_top(top)
        if self.family != "lgbm":
            return {posting_id: EntryExplanation(None, False) for posting_id in x.index}
        contributions = np.asarray(self.estimator.predict(x, pred_contrib=True))
        if (
            contributions.shape != (len(x), len(x.columns) + 1)
            or not np.isfinite(contributions).all()
        ):
            raise ValueError("invalid LightGBM contribution matrix")
        indicators = set(indicator_columns(self.reference, set(self.tiers)))
        columns = list(x.columns)
        private_users = {f"user_{name}" for name in self.reference.users} - {"user_unknown"}
        out: dict[str, EntryExplanation] = {}
        for row, posting_id in enumerate(x.index):
            candidates = sorted(
                (
                    (column, float(contributions[row, i]))
                    for i, column in enumerate(columns)
                    if contributions[row, i] > 0
                    and (not column.startswith(("account_", "user_")) or x.iat[row, i] == 1)
                ),
                key=lambda pair: (-pair[1], pair[0]),
            )
            user_factors_withheld = any(column in private_users for column, _ in candidates[:top])
            raised = [pair for pair in candidates if pair[0] not in private_users][:top]
            factors = [
                {
                    "feature": column,
                    "label": feature_label(column, x.iloc[row][column]),
                    "indicator": column in indicators,
                    "value": int(x.iloc[row][column])
                    if column in indicators
                    else float(x.iloc[row][column]),
                    "contribution": contribution,
                }
                for column, contribution in raised
            ]
            out[posting_id] = EntryExplanation(factors, user_factors_withheld)
        return out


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
