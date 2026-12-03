import pandas as pd
import pytest
from helpers import make_entry

from jerisk.baselines.jet import JetConfig, fit_jet_config, jet_rule_score
from jerisk.data.split import holdout_split, split_by_year
from jerisk.evaluation.topk import (
    production_k,
    random_baseline_hit_rate,
    topk_hit_rate,
    topk_recall,
)
from jerisk.features.build import build_entry_features, entry_amounts, fit_reference


def test_topk_perfect_ranking():
    s = pd.Series([0.9, 0.8, 0.1, 0.0])
    y = pd.Series([1, 1, 0, 0])
    assert topk_hit_rate(s, y, 2) == 1.0 and topk_recall(s, y, 2) == 1.0
    assert random_baseline_hit_rate(y) == 0.5


def test_production_k():
    assert production_k(250) == 2 and production_k(10) == 1


def test_jet_config_fitted_on_train_only(sample_ledger):
    train, holdout, _ = holdout_split(split_by_year(sample_ledger)[0])
    assert set(train.posting_id).isdisjoint(holdout.posting_id)
    config = fit_jet_config(train)
    assert config != fit_jet_config(pd.concat([train, holdout]))
    entries = train.drop_duplicates("posting_id")
    delays = (entries.posting_date - entries.document_date).dt.days
    assert config == JetConfig(delays.quantile(0.95), entry_amounts(train).quantile(0.99))


def test_jet_counts_each_rule_once():
    lines = make_entry(
        amount=1600, entered="2023-03-05 23:00", document_date="2023-03-01", gl_account=3400
    )
    lines.loc[lines.cd_flag == "C", "gl_account"] = 1000
    features = build_entry_features(lines, fit_reference(lines), frozenset({"R", "T"}))
    assert jet_rule_score(features, lines, JetConfig(3, 1550)).loc["x_1"] == 5
    assert jet_rule_score(features, lines, JetConfig(4, 1600, cash_threshold=1600)).loc["x_1"] == 2


def test_cash_rule_matches_dib(sample_ledger, ref):
    lines, _ = split_by_year(sample_ledger)
    features = build_entry_features(lines, ref, frozenset({"R", "T", "J"}))
    config = fit_jet_config(lines)
    scores = jet_rule_score(features, lines, config)
    no_cash = JetConfig(config.delay_p95_days, config.amount_p99, frozenset())
    cash = scores - jet_rule_score(features, lines, no_cash)
    assert cash.eq(features.jet_high_cash).all()
    assert cash.sum() > 0
    print(f"cash agreement: {len(cash)}/{len(cash)} ({cash.sum()} flagged)")


@pytest.mark.parametrize("column", ["is_weekend", "gl_account", "amount", "cd_flag"])
def test_jet_names_missing_input(ref, column):
    lines = make_entry(entered="2023-03-06 10:00")
    features = build_entry_features(lines, ref, frozenset({"R", "T"}))
    with pytest.raises(ValueError, match=column):
        jet_rule_score(
            features.drop(columns=column, errors="ignore"),
            lines.drop(columns=column, errors="ignore"),
            JetConfig(1, 100),
        )


def test_id_correlated_boundary_ties():
    scores = pd.Series([2, 1, 1, 1], index=["x", "ag", "b", "h"])
    labels = pd.Series([1, 1, 0, 0], index=scores.index)
    assert topk_hit_rate(scores, labels, 2) == pytest.approx(2 / 3)
    assert topk_recall(scores, labels, 2) == pytest.approx(2 / 3)


def test_metric_edge_cases():
    scores = pd.Series([1, 0])
    assert [production_k(n) for n in (150, 250, 350)] == [2, 2, 4]
    assert topk_hit_rate(scores, scores, 3) == 0.5
    with pytest.raises(ValueError, match="positive"):
        topk_recall(scores, scores * 0, 1)
