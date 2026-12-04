"""Request bodies for the Model API tests (unit and integration)."""

import copy

VALID: dict = {
    "posting_id": "t-1",
    "posting_date": "2024-03-05",
    "document_date": "2024-03-05",
    "entered_date": "2024-03-05T10:00:00",
    "user": "David",
    "text": "Rake",
    "lines": [
        {"gl_account": 3400, "amount": 100.0, "cd_flag": "D", "tax_rate": 0.0},
        {"gl_account": 1600, "amount": 100.0, "cd_flag": "C", "tax_rate": 0.0},
    ],
}


def _copy(payload: dict) -> dict:
    return copy.deepcopy(payload)


def with_amount(payload: dict, amount) -> dict:
    """Every line gets ``amount``, so the entry stays balanced."""
    out = _copy(payload)
    for line in out["lines"]:
        line["amount"] = amount
    return out


def with_account(payload: dict, account) -> dict:
    """The first (debit) line is booked on ``account``."""
    out = _copy(payload)
    out["lines"][0]["gl_account"] = account
    return out


def drop_line_field(payload: dict, field: str) -> dict:
    out = _copy(payload)
    del out["lines"][0][field]
    return out


def single_line(payload: dict) -> dict:
    out = _copy(payload)
    out["lines"] = out["lines"][:1]
    return out


def only_debits(payload: dict) -> dict:
    out = _copy(payload)
    for line in out["lines"]:
        line["cd_flag"] = "D"
    return out


def unbalanced(payload: dict) -> dict:
    out = _copy(payload)
    out["lines"][1]["amount"] = out["lines"][0]["amount"] + 50
    return out


def with_fields(payload: dict, **fields) -> dict:
    return {**_copy(payload), **fields}
