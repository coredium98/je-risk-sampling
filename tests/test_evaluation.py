import pandas as pd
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
    entries = train.drop_duplicates("posting_id")
    delays = (entries.posting_date - entries.document_date).dt.days
    assert config == JetConfig(delays.quantile(0.95), entry_amounts(train).quantile(0.99))


def test_jet_counts_each_rule_once():
    lines = make_entry(
        amount=1600, entered="2023-03-05 23:00", document_date="2023-03-01", gl_account=1000
    )
    features = build_entry_features(lines, fit_reference(lines), frozenset({"R", "T"}))
    assert jet_rule_score(features, JetConfig(3, 1550)).loc["x_1"] == 5
    assert jet_rule_score(features, JetConfig(4, 1600, cash_threshold=1600)).loc["x_1"] == 2
