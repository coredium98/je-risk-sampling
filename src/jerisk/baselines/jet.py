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


def jet_rule_score(features, lines, config: JetConfig) -> pd.Series:
    """Count five rules, including individual cash outflows above the cutoff."""
    for frame, columns in (
        (features, ["is_weekend", "is_after_hours", "amount_total", "delay_doc_to_post_days"]),
        (lines, ["posting_id", "cd_flag", "gl_account", "amount"]),
    ):
        for column in columns:
            if column not in frame or frame[column].isna().any():
                raise ValueError(f"missing JET input: {column}")
    if not lines.cd_flag.isin(["D", "C"]).all():
        raise ValueError("invalid JET input: cd_flag")
    if not features.index.is_unique or set(features.index) != set(lines.posting_id):
        raise ValueError("JET features and lines must cover the same posting_id values")
    cash_line = (
        lines.cd_flag.eq("C")
        & lines.gl_account.isin(config.cash_accounts)
        & lines.amount.gt(config.cash_threshold)
    )
    cash_entry = cash_line.groupby(lines.posting_id).any().reindex(features.index)
    amount = features["amount_total"]
    return (
        features["is_weekend"].astype(int)
        + features["is_after_hours"].astype(int)
        + (amount > config.amount_p99)
        + (features["delay_doc_to_post_days"] > config.delay_p95_days)
        + cash_entry
    )
