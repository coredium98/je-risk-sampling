"""Entry-level journal entry test baseline."""

from dataclasses import dataclass

import pandas as pd

from jerisk.features.build import entry_amounts


@dataclass(frozen=True)
class JetConfig:
    delay_p95_days: float
    amount_p99: float
    cash_accounts: frozenset[int] = frozenset({1000})
    cash_threshold: float = 1500.0


def fit_jet_config(train_lines) -> JetConfig:
    if train_lines.empty or not train_lines.posting_date.dt.year.eq(2023).all():
        raise ValueError("expected nonempty 2023 training lines")
    entries = train_lines.groupby("posting_id").first()
    delay = (entries.posting_date - entries.document_date).dt.days
    return JetConfig(float(delay.quantile(0.95)), float(entry_amounts(train_lines).quantile(0.99)))


def jet_rule_score(features, config: JetConfig) -> pd.Series:
    cash_columns = [f"account_{a}" for a in config.cash_accounts if f"account_{a}" in features]
    cash_entry = features[cash_columns].any(axis=1)
    amount = features["amount_total"]
    return (
        features["is_weekend"].astype(int)
        + features["is_after_hours"].astype(int)
        + (amount > config.amount_p99)
        + (features["delay_doc_to_post_days"] > config.delay_p95_days)
        + (cash_entry & (amount > config.cash_threshold))
    )
