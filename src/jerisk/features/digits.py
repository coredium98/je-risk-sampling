"""First-digit conformity against an empirical entry-amount reference."""

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class DigitTestResult:
    status: Literal["pass", "fail", "insufficient_data"]
    mad: float | None
    n: int


def _digits(amounts):
    values = np.asarray(amounts, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("expected positive finite entry amounts")
    return np.array([int(str(v).lstrip("0.")[0]) for v in values], dtype=int)


def _profile(digits):
    if not len(digits):
        raise ValueError("cannot profile an empty population")
    return np.bincount(digits, minlength=10)[1:] / len(digits)


def first_digit_profile(amounts) -> np.ndarray:
    return _profile(_digits(amounts))


def _reference(reference):
    profile = np.asarray(reference, dtype=float)
    if profile.shape != (9,) or (profile < 0).any() or not np.isclose(profile.sum(), 1):
        raise ValueError("expected nine digit probabilities summing to one")
    return profile


def digit_profile_test(
    amounts, reference, mad_threshold: float, min_n: int = 300
) -> DigitTestResult:
    if min_n < 1 or not np.isfinite(mad_threshold) or mad_threshold < 0:
        raise ValueError("expected a positive minimum count and a finite nonnegative threshold")
    digits = _digits(amounts)
    if len(digits) < min_n:
        return DigitTestResult("insufficient_data", None, len(digits))
    mad = float(np.abs(_profile(digits) - _reference(reference)).mean())
    return DigitTestResult("fail" if mad > mad_threshold else "pass", mad, len(digits))


def calibrate_mad_threshold(
    amounts_2023_holdout,
    reference,
    window: int = 300,
    n_windows: int = 200,
    q: float = 0.99,
    seed=0,
) -> float:
    digits = _digits(amounts_2023_holdout)
    reference = _reference(reference)
    if not len(digits) or min(window, n_windows) < 1 or not 0 <= q <= 1:
        raise ValueError("invalid calibration population or window parameters")
    rng = np.random.default_rng(seed)
    deviations = []
    for _ in range(n_windows):
        sample = rng.choice(digits, window, replace=len(digits) < window)
        deviations.append(np.abs(_profile(sample) - reference).mean())
    return float(np.quantile(deviations, q))
