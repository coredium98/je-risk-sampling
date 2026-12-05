"""First-digit conformity against an empirical entry-amount reference."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from jerisk.features.build import entry_amounts, entry_labels, leading_digit


@dataclass(frozen=True)
class DigitTestResult:
    status: Literal["pass", "fail", "insufficient_data"]
    mad: float | None
    n: int


def clean_entry_amounts(lines):
    """Return debit totals only for entries whose lines are all labelled normal."""
    if not lines.label.isin([0, 1]).all():
        raise ValueError("expected a binary label on every calibration line")
    normal = entry_labels(lines).eq(0)
    return entry_amounts(lines[lines.posting_id.isin(normal[normal].index)])


def _digits(amounts):
    values = np.asarray(amounts, dtype=float)
    if (
        values.ndim != 1
        or not np.isfinite(values).all()
        or (values < 0.01).any()
        or (values > 10_000_000).any()
    ):
        raise ValueError("expected entry amounts between 0.01 and 10,000,000")
    cents = np.rint(values * 100).astype("int64")
    if not np.array_equal(values, cents / 100):
        raise ValueError("expected entry amounts with at most two decimal places")
    return np.fromiter(map(leading_digit, cents), dtype=int, count=len(cents))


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


def _test(digits, reference, mad_threshold: float, min_n: int) -> DigitTestResult:
    if min_n < 1 or not np.isfinite(mad_threshold) or mad_threshold < 0:
        raise ValueError("expected a positive minimum count and a finite nonnegative threshold")
    if len(digits) < min_n:
        return DigitTestResult("insufficient_data", None, len(digits))
    mad = float(np.abs(_profile(digits) - _reference(reference)).mean())
    return DigitTestResult("fail" if mad > mad_threshold else "pass", mad, len(digits))


def digit_profile_test(
    amounts, reference, mad_threshold: float, min_n: int = 300
) -> DigitTestResult:
    return _test(_digits(amounts), reference, mad_threshold, min_n)


def digit_profile_test_cents(
    cents, reference, mad_threshold: float, min_n: int = 300
) -> DigitTestResult:
    """``digit_profile_test`` on entry totals in integer cents (``entry_cents``).

    An entry total is a sum of lines, each at most 10,000,000, so the total itself has no
    upper bound: only a positive whole number of cents is required.
    """
    values = np.asarray(cents)
    if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer) or (values < 1).any():
        raise ValueError("expected entry totals as positive integer cents")
    digits = np.fromiter(map(leading_digit, values.tolist()), dtype=int, count=len(values))
    return _test(digits, reference, mad_threshold, min_n)


CALIBRATION_WINDOW = 300
CALIBRATION_N_WINDOWS = 200
CALIBRATION_Q = 0.99
CALIBRATION_SEED = 0


def calibration_windows(
    population,
    window: int = CALIBRATION_WINDOW,
    n_windows: int = CALIBRATION_N_WINDOWS,
    seed=CALIBRATION_SEED,
) -> list[np.ndarray]:
    """``n_windows`` samples of ``window`` items of ``population``, with a seeded RNG.

    Sampling is with replacement only when the population is smaller than a window. The digit
    MAD threshold and the monitoring drift-share threshold draw their normal windows here, so
    with the same population order and parameters they measure the same windows.
    """
    population = np.asarray(population)
    if not len(population) or min(window, n_windows) < 1:
        raise ValueError("invalid calibration population or window parameters")
    rng = np.random.default_rng(seed)
    return [
        rng.choice(population, window, replace=len(population) < window) for _ in range(n_windows)
    ]


def calibrate_mad_threshold(
    amounts_2023_holdout,
    reference,
    window: int = CALIBRATION_WINDOW,
    n_windows: int = CALIBRATION_N_WINDOWS,
    q: float = CALIBRATION_Q,
    seed=CALIBRATION_SEED,
) -> float:
    """Calibrate on label-0 entry totals from the calibration half (clean_entry_amounts)."""
    digits = _digits(amounts_2023_holdout)
    reference = _reference(reference)
    if not len(digits) or min(window, n_windows) < 1 or not 0 <= q <= 1:
        raise ValueError("invalid calibration population or window parameters")
    deviations = [
        np.abs(_profile(sample) - reference).mean()
        for sample in calibration_windows(digits, window, n_windows, seed)
    ]
    return float(np.quantile(deviations, q))
