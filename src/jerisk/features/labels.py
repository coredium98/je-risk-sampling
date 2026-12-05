"""Plain-English labels for the entry feature columns of tiers R and T.

The fixed names are listed explicitly. The two generated families (one column per debit account
and per user seen in training) follow the names written in ``build.py``. A name that is neither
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
ACCOUNT_PREFIX = "account_"
USER_PREFIX = "user_"


def feature_label(feature: str) -> str:
    """The label of one feature column of tiers R and T; ``KeyError`` for any other name."""
    if feature in FIXED_LABELS:
        return FIXED_LABELS[feature]
    if feature.startswith(ACCOUNT_PREFIX) and feature[len(ACCOUNT_PREFIX) :].isdecimal():
        return f"Debit to account {feature[len(ACCOUNT_PREFIX) :]}"
    if feature.startswith(USER_PREFIX) and len(feature) > len(USER_PREFIX):
        return f"Entered by user {feature[len(USER_PREFIX) :]}"
    raise KeyError(f"no label for feature {feature!r}")
