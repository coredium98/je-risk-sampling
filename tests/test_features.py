import numpy as np
import pandas as pd
import pytest
from helpers import make_entry

from jerisk.data.schema import TRAINING_COLUMNS
from jerisk.data.split import holdout_split, split_by_year
from jerisk.features.build import (
    ReferenceStats,
    build_entry_features,
    entry_amounts,
    entry_labels,
    fit_reference,
    indicator_columns,
)

RT = frozenset({"R", "T"})


def test_known_entry_features(ref):
    f = build_entry_features(make_entry(amount=2000.00, entered="2024-03-09 23:10:00"), ref, RT)
    f = f.iloc[0]
    assert f.is_weekend == 1 and f.is_after_hours == 1 and f.is_round_100 == 1
    assert f.first_digit == 2


@pytest.mark.parametrize(
    ("amount", "digit", "round_100"),
    [
        (0.01, 1, 0),
        (0.05, 5, 0),
        (9999.99, 9, 0),
        (2000.00, 2, 1),
        (2050.00, 2, 0),
        (10_000_000.00, 1, 1),
    ],
)
def test_amount_features_from_cents(ref, amount, digit, round_100):
    f = build_entry_features(make_entry(amount=amount), ref, frozenset({"R"})).iloc[0]
    assert f.first_digit == digit and f.is_round_100 == round_100


def test_sub_cent_total_is_rejected(ref):
    with pytest.raises(ValueError, match="x_1"):
        build_entry_features(make_entry(amount=0.001), ref, RT)


def test_reference_is_fitted_on_training_only(ref, sample_ledger):
    train, holdout, _ = holdout_split(split_by_year(sample_ledger)[0])
    assert ref == fit_reference(train)
    # a user and an account that exist only in the holdout are unknown to a train-only reference
    only = holdout[holdout["posting_id"] == holdout["posting_id"].iloc[0]].copy()
    only["user"] = "HoldoutOnly"
    only.loc[only["cd_flag"] == "D", "gl_account"] = 9998
    fitted = fit_reference(pd.concat([train, only]))  # what a leaky fixture would learn
    assert "HoldoutOnly" in fitted.users and 9998 in fitted.accounts
    assert "HoldoutOnly" not in ref.users and 9998 not in ref.accounts
    f = build_entry_features(only, ref, frozenset({"R"})).iloc[0]
    assert f.user_unknown == 1 and f.account_unknown == 1


def test_tier_R_has_no_time_or_jet(ref, sample_ledger):
    cols = set(build_entry_features(sample_ledger, ref, frozenset({"R"})).columns)
    assert not {"is_weekend", "weekend", "nwh", "top_n"} & cols


def test_never_uses_label(ref, sample_ledger):
    cols = set(build_entry_features(sample_ledger, ref, frozenset({"R", "T", "J"})).columns)
    assert not {"label", "marking"} & cols


def test_unseen_user_and_account(ref):
    f = build_entry_features(make_entry(user="Zoe", gl_account=9999), ref, frozenset({"R"}))
    f = f.iloc[0]
    assert f.user_unknown == 1 and f.account_unknown == 1
    onehots = [c for c in f.index if c.startswith(("user_", "account_")) and "unknown" not in c]
    assert f[onehots].sum() == 0


def test_known_user_and_account_onehot(ref):
    f = build_entry_features(make_entry(user="David", gl_account=3400), ref, frozenset({"R"}))
    f = f.iloc[0]
    assert f.user_David == 1 and f.account_3400 == 1
    assert f.user_unknown == 0 and f.account_unknown == 0


def test_columns_stable_between_train_and_serve(ref, sample_ledger):
    full = build_entry_features(sample_ledger, ref, RT)
    serving = make_entry()[list(TRAINING_COLUMNS)]  # exactly what the API can provide
    one = build_entry_features(serving, ref, RT)
    assert list(full.columns) == list(one.columns)


def test_entry_alone_equals_entry_in_batch(ref, sample_ledger):
    # unknown account: scored through the pooled quantiles, alone or in a batch
    extra = make_entry(amount=1234.56, gl_account=9999)
    batch = pd.concat([sample_ledger, extra], ignore_index=True)
    alone = build_entry_features(extra[list(TRAINING_COLUMNS)], ref, RT).loc["x_1"]
    in_batch = build_entry_features(batch, ref, RT).loc["x_1"]
    pd.testing.assert_series_equal(alone, in_batch, check_names=False)
    pooled = np.asarray(ref.pooled_quantiles)
    expected = np.searchsorted(pooled, 1234.56, side="right") / len(pooled)
    assert alone["amount_pct_in_account"] == pytest.approx(expected)
    assert 0 < expected < 1  # not a constant percentile


def test_amount_is_sum_of_debits(sample_ledger):
    amounts = entry_amounts(sample_ledger)
    debits = sample_ledger[sample_ledger.cd_flag == "D"].groupby("posting_id")["amount"].sum()
    pd.testing.assert_series_equal(amounts.loc[debits.index], debits.rename(amounts.name))
    f = entry_amounts(make_entry(amount=250.0))
    assert f.iloc[0] == 250.0


def test_time_and_text_features(ref):
    e = make_entry(
        entered="2024-03-05 06:59:00",
        posting_date="2024-03-04",
        document_date="2024-03-01",
        text="",
    )
    f = build_entry_features(e, ref, RT).iloc[0]
    assert f.is_after_hours == 1 and f.posting_hour == 6 and f.is_weekend == 0
    assert f.delay_doc_to_post_days == 3 and f.delay_post_to_entry_days == 1
    assert f.has_text == 0
    assert (
        build_entry_features(make_entry(entered="2024-03-05 19:00:00"), ref, RT).iloc[0][
            "is_after_hours"
        ]
        == 1
    )
    assert (
        build_entry_features(make_entry(entered="2024-03-05 12:00:00"), ref, RT).iloc[0][
            "is_after_hours"
        ]
        == 0
    )


def test_percentile_in_unit_range(ref, sample_ledger):
    pct = build_entry_features(sample_ledger, ref, frozenset({"R"}))["amount_pct_in_account"]
    assert pct.between(0, 1).all()
    unknown = build_entry_features(make_entry(gl_account=9999), ref, frozenset({"R"}))
    assert 0 <= unknown.iloc[0]["amount_pct_in_account"] <= 1


def test_tier_J_prefixed_and_requires_flags(ref, sample_ledger):
    f = build_entry_features(sample_ledger, ref, frozenset({"J"}))
    assert set(f.columns) == {
        "jet_weekend",
        "jet_nwh",
        "jet_promptly",
        "jet_top_n",
        "jet_high_cash",
    }
    with pytest.raises(ValueError):
        build_entry_features(make_entry().drop(columns=["weekend", "nwh"]), ref, frozenset({"J"}))


def test_entry_labels(sample_ledger):
    labels = entry_labels(sample_ledger)
    assert labels.index.is_unique and set(labels.unique()) <= {0, 1}


def test_reference_json_roundtrip(ref):
    assert ReferenceStats.from_json(ref.to_json()) == ref


def test_entry_without_debit_line_is_rejected(ref):
    credit_only = make_entry()
    credit_only["cd_flag"] = "C"
    with pytest.raises(ValueError, match="x_1"):
        build_entry_features(credit_only, ref, frozenset({"R"}))


@pytest.mark.parametrize("tiers", [("R", "T"), ["R", "T"], {"R", "T"}])
def test_tiers_accept_any_collection_of_names(ref, sample_ledger, tiers):
    expected = build_entry_features(sample_ledger, ref, frozenset({"R", "T"}))
    pd.testing.assert_frame_equal(build_entry_features(sample_ledger, ref, tiers), expected)


def test_tiers_as_plain_string_raise_type_error(ref, sample_ledger):
    # a string would otherwise be read character by character: "RT" -> {"R", "T"}
    with pytest.raises(TypeError, match="collection of tier names"):
        build_entry_features(sample_ledger, ref, "RT")


@pytest.mark.parametrize(
    ("tiers", "message"),
    [
        (frozenset(), "at least one tier"),
        ({"R", "X"}, r"unknown tiers: \['X'\]"),
    ],
)
def test_tiers_invalid_raise_clear_error(ref, sample_ledger, tiers, message):
    with pytest.raises(ValueError, match=message):
        build_entry_features(sample_ledger, ref, tiers)


# --- PR #20 round 6: indicator columns are declared, never inferred ------------------------


@pytest.mark.parametrize("tiers", [{"R"}, {"T"}, {"R", "T"}], ids=["R", "T", "RT"])
def test_declared_indicator_columns_are_built_as_zero_or_one(sample_ledger, ref, tiers):
    """Every column ``indicator_columns`` declares is built, once, with values in {0, 1}."""
    train = holdout_split(split_by_year(sample_ledger)[0])[0]
    built = build_entry_features(train[list(TRAINING_COLUMNS)], ref, tiers)
    declared = indicator_columns(ref, tiers)
    assert declared and len(set(declared)) == len(declared)
    assert set(declared) <= set(built.columns)
    for column in declared:
        assert set(built[column].unique()) <= {0, 1}, column
    # Discrete columns that take other values are never declared.
    assert not {"first_digit", "n_lines", "tax_rate_max", "posting_hour"} & set(declared)


def test_tier_j_declares_no_indicator_and_a_string_of_tiers_is_refused(ref):
    assert indicator_columns(ref, {"J"}) == []
    with pytest.raises(TypeError):
        indicator_columns(ref, "RT")
