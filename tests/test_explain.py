"""``RiskModel.explain`` and ``feature_label``: top positive TreeSHAP contributions per entry."""

import numpy as np
import pandas as pd
import pytest

from jerisk.data.split import holdout_split, split_by_year
from jerisk.features.build import build_entry_features, fit_reference, indicator_columns
from jerisk.features.labels import feature_label
from jerisk.training.risk_model import fit_risk_model

PARAMS = {"n_estimators": 50}


@pytest.fixture(scope="module")
def split(sample_ledger):
    train, holdout, _ = holdout_split(split_by_year(sample_ledger)[0])
    return train, holdout


@pytest.fixture(scope="module")
def lgbm(split):
    return fit_risk_model(split[0], "lgbm", "RT", PARAMS, seed=42)


@pytest.fixture(scope="module")
def iforest(split):
    return fit_risk_model(split[0], "iforest", "RT", {}, seed=42)


@pytest.fixture(scope="module")
def holdout_lines(split):
    return split[1]


@pytest.fixture(scope="module")
def explained(lgbm, holdout_lines):
    return lgbm.explain(holdout_lines)


def test_at_most_three_positive_sorted_descending(explained, holdout_lines):
    assert set(explained) == set(holdout_lines["posting_id"])
    for items in explained.values():
        assert len(items) <= 3
        values = [item["contribution"] for item in items]
        assert all(v > 0 for v in values)
        assert values == sorted(values, reverse=True)
    assert any(len(items) == 3 for items in explained.values())


def test_contributions_match_lightgbm_pred_contrib(lgbm, holdout_lines, explained):
    x = build_entry_features(holdout_lines, lgbm.reference, {"R", "T"})
    raw = np.asarray(lgbm.estimator.predict(x, pred_contrib=True))
    assert raw.shape == (len(x), len(x.columns) + 1)
    columns = list(x.columns)
    for row, posting_id in enumerate(x.index):
        for item in explained[posting_id]:
            expected = raw[row, columns.index(item["feature"])]
            assert item["contribution"] == pytest.approx(expected)
            assert item["value"] == pytest.approx(x.iloc[row][item["feature"]])
        positives = sorted(raw[row, :-1][raw[row, :-1] > 0], reverse=True)[:3]
        assert [i["contribution"] for i in explained[posting_id]] == pytest.approx(positives)


def test_top_bounds_the_list_and_fewer_positives_give_fewer_items(lgbm, holdout_lines):
    one = lgbm.explain(holdout_lines, top=1)
    many = lgbm.explain(holdout_lines, top=500)
    assert all(len(items) <= 1 for items in one.values())
    assert all(
        many[pid][:1] == items for pid, items in one.items()
    )  # top=1 is the head of the full list
    assert any(len(items) < 3 for items in many.values())  # fewer positives than the default top
    assert max(len(items) for items in many.values()) > 3  # top is not capped at 3


def test_indicator_values_are_ints_and_others_floats(lgbm, explained):
    indicators = set(indicator_columns(lgbm.reference, {"R", "T"}))
    seen = {item["feature"]: item for items in explained.values() for item in items}
    assert any(f in indicators for f in seen) and any(f not in indicators for f in seen)
    for feature, item in seen.items():
        expected = int if feature in indicators else float
        assert type(item["value"]) is expected
        assert item["label"] == feature_label(feature)


def test_isolation_forest_has_no_explanation(iforest, holdout_lines):
    out = iforest.explain(holdout_lines)
    assert set(out) == set(holdout_lines["posting_id"])
    assert all(value is None for value in out.values())


@pytest.mark.parametrize("top", [0, -1, True, 1.5, "3"])
def test_top_must_be_a_positive_integer(lgbm, holdout_lines, top):
    with pytest.raises(ValueError, match="top must be a positive integer"):
        lgbm.explain(holdout_lines, top=top)


def test_empty_input_gives_empty_mapping_and_still_rejects_missing_columns(lgbm, holdout_lines):
    assert lgbm.explain(holdout_lines.iloc[:0]) == {}
    with pytest.raises(ValueError, match="missing required columns"):
        lgbm.explain(pd.DataFrame({"posting_id": []}))


def test_predict_columns_are_unchanged(lgbm, holdout_lines):
    out = lgbm.predict(None, holdout_lines)
    assert list(out.columns) == ["posting_id", "score"]


def test_feature_label_covers_every_feature_column(sample_ledger):
    train, holdout, _ = holdout_split(split_by_year(sample_ledger)[0])
    ref = fit_reference(train)
    columns = build_entry_features(holdout, ref, {"R", "T"}).columns
    labels = {column: feature_label(column) for column in columns}
    assert all(isinstance(label, str) and label for label in labels.values())
    assert len(set(labels.values())) == len(labels)
    assert feature_label(f"account_{ref.accounts[0]}") == f"Debit to account {ref.accounts[0]}"
    assert feature_label(f"user_{ref.users[0]}") == f"Entered by user {ref.users[0]}"


@pytest.mark.parametrize("name", ["nope", "account_", "account_x", "user_", ""])
def test_feature_label_rejects_unknown_names(name):
    with pytest.raises(KeyError):
        feature_label(name)
