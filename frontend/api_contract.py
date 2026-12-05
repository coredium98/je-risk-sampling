"""Error codes of the Model API 422 contract and the user-facing message for each.

The frontend decides what to show from the code only, never from the API's message text.
"""

ERROR_CODES = frozenset(
    {
        "amount_not_positive",
        "amount_too_large",
        "amount_too_precise",
        "amount_not_numeric",
        "line_field_missing",
        "too_few_lines",
        "entry_one_sided",
        "entry_unbalanced",
        "field_invalid",
        "period_empty",
    }
)

_DEBIT_AND_CREDIT = "An entry needs at least one debit and one credit line"

ERROR_MESSAGES: dict[str, str] = {
    "amount_not_positive": "Amount must be greater than 0",
    "amount_too_large": "Amount must be at most 10,000,000",
    "amount_too_precise": "Amount can have at most 2 decimals",
    "amount_not_numeric": "Amount must be a number",
    "line_field_missing": "Every line needs an account and a debit/credit side",
    "too_few_lines": _DEBIT_AND_CREDIT,
    "entry_one_sided": _DEBIT_AND_CREDIT,
    "entry_unbalanced": "Debits and credits must balance",
    "field_invalid": "Please check this field",
    # /sample only: no scored journal entry is posted in the chosen period.
    "period_empty": "No scored journal entry is posted in this period; choose another period",
}


def message_for(code: object) -> str:
    """User message for a code; unknown or malformed codes fall back to field_invalid."""
    if isinstance(code, str) and code in ERROR_MESSAGES:
        return ERROR_MESSAGES[code]
    return ERROR_MESSAGES["field_invalid"]


# Frontend-only: the API answered field_invalid for a header field the user left empty. The
# frontend sets this code itself from the empty input, never from the API's message text.
FIELD_REQUIRED_CODE = "field_required"
FIELD_REQUIRED_MESSAGE = "This field is required"


POSTING_ID_UNKNOWN_CODE = "posting_id_unknown"
POSTING_ID_UNKNOWN_MESSAGE = "No scored entry has this posting ID."


# 409, not a 422: a different entry is already stored under this posting_id. It is not a
# validation failure, so it stays outside ERROR_CODES and the user is asked for another ID.
POSTING_ID_CONFLICT_CODE = "posting_id_conflict"
POSTING_ID_CONFLICT_MESSAGE = (
    "This posting ID already holds a different entry; a changed entry needs a different posting ID"
)


# The audited period: the API refuses a posting date outside it (Task 1b serving rule, fiscal
# years of ``jerisk.data.schema.FISCAL_YEARS``). The frontend image does not install ``jerisk``,
# so the bounds are repeated here; tests/test_frontend.py checks that both agree.
AUDITED_PERIOD = ("2023-01-01", "2024-12-31")


# 500 from GET /sample/{id} and /sample/{id}.md: the stored working paper no longer agrees with its
# own data hash (it was altered after it was built). Keyed on the code, never on the detail text.
PAPER_INTEGRITY_CODE = "paper_integrity_failed"
PAPER_INTEGRITY_MESSAGE = (
    "This working paper failed its integrity check: its stored content no longer matches its "
    "data hash, so it may have been altered. Do not rely on it; build a new sample."
)


# 503 codes of the Model API: no model served yet (a warm-up), or a served model that cannot
# explain a sample (no reference statistics; not a warm-up). Keyed on the code, never the detail.
MODEL_NOT_READY_CODE = "model_not_ready"
SAMPLING_UNAVAILABLE_CODE = "sampling_unavailable"
SAMPLING_UNAVAILABLE_MESSAGE = (
    "Sampling is not available with the model currently served. Scoring single entries still "
    "works; please try again after the next model update."
)
