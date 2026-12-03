import pytest
from helpers import make_entry

from jerisk.features.build import (
    ReferenceStats,
    build_entry_features,
    entry_amounts,
    entry_labels,
)

RT = frozenset({"R", "T"})


def test_known_entry_features(ref):
    f = build_entry_features(make_entry(amount=2000.00, entered="2024-03-09 23:10:00"), ref, RT)
    f = f.iloc[0]
    assert f.is_weekend == 1 and f.is_after_hours == 1 and f.is_round_100 == 1
    assert f.first_digit == 2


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
    one = build_entry_features(make_entry(), ref, RT)
    assert list(full.columns) == list(one.columns)


def test_amount_is_sum_of_debits(sample_ledger):
    amounts = entry_amounts(sample_ledger)
    debits = sample_ledger[sample_ledger.cd_flag == "D"].groupby("posting_id")["amount"].sum()
    assert amounts.loc[debits.index].equals(debits.rename(amounts.name))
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
