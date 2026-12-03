"""Column contract of the DIB General Ledger dataset.

Validation rules are added in Task 1b.
"""

REQUIRED_COLUMNS: tuple[str, ...] = (
    "posting_id",
    "document_date",
    "posting_date",
    "entered_date",
    "gl_account",
    "gl_account_name",
    "amount",
    "cd_flag",
    "user",
    "tax_rate",
    "ref_id",
    "text",
    "promptly",
    "weekend",
    "nwh",
    "label",
    "marking",
    "top_n",
    "high_cash",
)

TRAINING_COLUMNS: tuple[str, ...] = (
    "posting_id",
    "posting_date",
    "document_date",
    "entered_date",
    "gl_account",
    "amount",
    "cd_flag",
    "tax_rate",
    "user",
    "text",
)
