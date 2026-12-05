import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jerisk.data.download import fetch_dib, load_ledger
from jerisk.data.split import holdout_split, split_by_year
from jerisk.features.build import entry_amounts
from jerisk.features.digits import (
    calibrate_mad_threshold,
    clean_entry_amounts,
    digit_profile_test,
    first_digit_profile,
)


@pytest.fixture(scope="module")
def partitions(sample_ledger):
    return split_amounts(sample_ledger)


def split_amounts(sample_ledger):
    train, holdout, _ = holdout_split(split_by_year(sample_ledger)[0])
    calibration, acceptance, _ = holdout_split(holdout, frac=0.5, seed=42)
    assert set(calibration.posting_id).isdisjoint(acceptance.posting_id)
    return entry_amounts(train), clean_entry_amounts(calibration), clean_entry_amounts(acceptance)


def test_clean_windows_pass(partitions):
    _, passed = acceptance_result(partitions)
    assert passed >= 48


def acceptance_result(partitions):
    train, calibration, acceptance = partitions
    reference = first_digit_profile(train)
    threshold = calibrate_mad_threshold(calibration, reference)
    rng = np.random.default_rng(1)
    windows = [rng.choice(acceptance, 300, replace=len(acceptance) < 300) for _ in range(50)]
    return threshold, sum(
        digit_profile_test(w, reference, threshold).status == "pass" for w in windows
    )


def test_fabricated_amounts_fail(partitions):
    train, calibration, _ = partitions
    reference = first_digit_profile(train)
    threshold = calibrate_mad_threshold(calibration, reference)
    fake = pd.Series(np.random.default_rng(0).uniform(5000, 9999, 300)).round(2)
    assert digit_profile_test(fake, reference, threshold).status == "fail"


def test_small_window_is_insufficient(partitions):
    reference = first_digit_profile(partitions[0])
    result = digit_profile_test(pd.Series([1.0] * 50), reference, 0.01)
    assert (result.status, result.mad, result.n) == ("insufficient_data", None, 50)


def test_profile_orders_digits_one_to_nine():
    np.testing.assert_array_equal(
        first_digit_profile([0.01, 20, 199, 900]), [0.5, 0.25, 0, 0, 0, 0, 0, 0, 0.25]
    )


@pytest.mark.parametrize("amount", [1e-9, 1.234, 10_000_000.01])
def test_cents_contract(amount):
    with pytest.raises(ValueError, match="amount"):
        first_digit_profile([amount])


def test_only_normal_entries_in_clean_windows(sample_ledger):
    lines, _ = split_by_year(sample_ledger)
    labels = lines.groupby("posting_id").label.max()
    assert set(clean_entry_amounts(lines).index) == set(labels[labels == 0].index)


@pytest.mark.integration
def test_full_dib_clean_acceptance():
    cache = Path(os.getenv("DIB_CACHE_DIR", Path.home() / ".cache" / "jerisk"))
    parts = split_amounts(load_ledger(fetch_dib(cache)))
    assert min(len(parts[1]), len(parts[2])) >= 300
    threshold, passed = acceptance_result(parts)
    print(f"Full DIB: sizes={tuple(map(len, parts))}, MAD={threshold}, accepted={passed}/50")
    assert passed / 50 >= 0.95


def test_digit_test_on_cents_has_no_upper_bound_on_entry_totals():
    from jerisk.features.digits import digit_profile_test_cents

    reference = np.full(9, 1 / 9)
    totals = np.array([1_200_000_000] * 299 + [250], dtype="int64")  # 12,000,000.00 and 2.50
    result = digit_profile_test_cents(totals, reference, 1.0)
    assert result.status == "pass" and result.n == 300
    assert result.mad == pytest.approx(
        np.abs(np.array([299, 1, 0, 0, 0, 0, 0, 0, 0]) / 300 - reference).mean()
    )


@pytest.mark.parametrize("totals", [[0, 5], [1.5, 2.0]])
def test_digit_test_on_cents_needs_positive_whole_cents(totals):
    from jerisk.features.digits import digit_profile_test_cents

    with pytest.raises(ValueError):
        digit_profile_test_cents(np.asarray(totals), np.full(9, 1 / 9), 1.0, min_n=1)
