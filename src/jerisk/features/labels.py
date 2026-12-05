"""Plain-English labels for the entry feature columns of tiers R and T.

The fixed names are listed explicitly. Generated debit-account columns follow the names written
in ``build.py``. Training-user columns intentionally have no public label. Any unsupported name
raises ``KeyError``: a label is never guessed.
"""

FIXED_LABELS = {
    "amount_total": "Entry amount",
    "amount_log": "Log of one plus the entry amount",
    "amount_pct_in_account": "Amount percentile against the reference",
    "first_digit": "First digit of the amount",
    "is_round_100": "Round amount (a multiple of 100)",
    "n_lines": "Number of lines",
    "n_debit_lines": "Number of debit lines",
    "n_credit_lines": "Number of credit lines",
    "n_accounts": "Number of accounts",
    "account_unknown": "Debit to an account not seen in training",
    "tax_rate_max": "Highest tax rate",
    "user_unknown": "Entered by a user not seen in training",
    "has_text": "Has a description",
    "is_weekend": "Entered on a weekend",
    "posting_hour": "Hour of entry",
    "is_after_hours": "Entered after hours (before 7:00 or from 19:00)",
    "delay_doc_to_post_days": "Days from document to posting",
    "delay_post_to_entry_days": "Days from posting to entry",
}
ZERO_INDICATOR_LABELS = {
    "is_round_100": "Amount not a multiple of 100",
    "has_text": "No description",
    "is_weekend": "Entered on a weekday",
    "is_after_hours": "Entered during business hours (from 7:00 to before 19:00)",
}
ACCOUNT_PREFIX = "account_"


def feature_label(feature: str, value: float | None = None) -> str:
    """Public label for an observed feature value; ``KeyError`` for private or unknown names."""
    if value == 0 and feature in ZERO_INDICATOR_LABELS:
        return ZERO_INDICATOR_LABELS[feature]
    if feature in FIXED_LABELS:
        return FIXED_LABELS[feature]
    if feature.startswith(ACCOUNT_PREFIX) and feature[len(ACCOUNT_PREFIX) :].isdecimal():
        return f"Debit to account {feature[len(ACCOUNT_PREFIX) :]}"
    raise KeyError(f"no label for feature {feature!r}")
