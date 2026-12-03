import numpy as np
import pandas as pd
import pytest

from jerisk.data.split import holdout_split, split_by_year
from jerisk.features.build import entry_amounts
from jerisk.features.digits import calibrate_mad_threshold, digit_profile_test, first_digit_profile


@pytest.fixture(scope="module")
def partitions(sample_ledger):
    train, holdout, _ = holdout_split(split_by_year(sample_ledger)[0])
    calibration, acceptance, _ = holdout_split(holdout, frac=0.5, seed=42)
    assert set(calibration.posting_id).isdisjoint(acceptance.posting_id)
    return entry_amounts(train), entry_amounts(calibration), entry_amounts(acceptance)


def test_clean_windows_pass(partitions):
    train, calibration, acceptance = partitions
    reference = first_digit_profile(train)
    threshold = calibrate_mad_threshold(calibration, reference)
    rng = np.random.default_rng(1)
    windows = [rng.choice(acceptance, 300, replace=len(acceptance) < 300) for _ in range(50)]
    assert (
        np.mean([digit_profile_test(w, reference, threshold).status == "pass" for w in windows])
        >= 0.95
    )


def test_fabricated_amounts_fail(partitions):
    train, calibration, _ = partitions
    reference = first_digit_profile(train)
    threshold = calibrate_mad_threshold(calibration, reference)
    fake = pd.Series(np.random.default_rng(0).uniform(5000, 9999, 300))
    assert digit_profile_test(fake, reference, threshold).status == "fail"


def test_small_window_is_insufficient(partitions):
    reference = first_digit_profile(partitions[0])
    result = digit_profile_test(pd.Series([1.0] * 50), reference, 0.01)
    assert (result.status, result.mad, result.n) == ("insufficient_data", None, 50)


def test_profile_orders_digits_one_to_nine():
    np.testing.assert_array_equal(
        first_digit_profile([0.01, 20, 199, 900]), [0.5, 0.25, 0, 0, 0, 0, 0, 0, 0.25]
    )
