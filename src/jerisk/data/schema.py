"""Data contract of the DIB General Ledger dataset: columns, chart of accounts, validation.

Rules and rationale: docs/data-contract.md.
"""

from typing import Literal

import numpy as np
import pandas as pd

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

# A proxy, not an official chart: DIB publishes none. These are the 25 accounts observed in
# DIB 2023-2024; account 2020 "Prior-period expenses" appears once, in 2024. An account outside
# this list is an alert (``account_unknown``), not a rejection.
CHART_OF_ACCOUNTS: dict[int, str] = {
    980: "Prepaid expenses",
    1000: "Cash-in-hand",
    1100: "Bank (Postbank)",
    1200: "Bank",
    1400: "Trade receivables",
    1576: "Deductible input tax, 19%",
    1600: "Trade payables",
    1700: "Other liabilities",
    1776: "VAT, 19%",
    2020: "Prior-period expenses",
    3400: "Cost of merchandise, 19% input tax",
    4100: "Wages and salaries",
    4120: "Salaries",
    4130: "Statutory social security expenses",
    4210: "Rent immovable property",
    4240: "Gas, electricity, water",
    4250: "Cleaning",
    4260: "Maintenance of operating premises",
    4360: "Insurance premiums",
    4580: "Other vehicle costs",
    4600: "Advertising expenses",
    4710: "Packaging materials",
    4930: "Office supplies",
    4950: "Legal and consulting expenses",
    8400: "Revenue, 19%",
}

KNOWN_USERS: frozenset[str] = frozenset({"Alice", "Bob", "Charlie", "David", "Fred", "Max"})

FISCAL_YEARS: tuple[int, ...] = (2023, 2024)
MIN_AMOUNT = 0.01
MAX_AMOUNT = 10_000_000.0
# Observed value domains of the JET columns in DIB: promptly is 1-3 and weekend 0-2 (graded
# codes, not 0/1); the other three are 0/1.
_JET_DOMAINS: dict[str, tuple[int, ...]] = {
    "promptly": (1, 2, 3),
    "weekend": (0, 1, 2),
    "nwh": (0, 1),
    "top_n": (0, 1),
    "high_cash": (0, 1),
}
MARKING_MAX = 8

# Columns checked for missing values besides the mode's required set: none. ``text`` is the one
# required column allowed to be empty (an empty description is an alert, not a rejection).
_NULLABLE_COLUMNS = frozenset({"text"})
# An empty or whitespace-only identifier counts as missing; it would merge unrelated lines.
_IDENTIFIER_COLUMNS = frozenset({"posting_id", "ref_id"})
_DATE_COLUMNS = ("document_date", "posting_date", "entered_date")


class DataValidationError(ValueError):
    """A ledger breaks the data contract. ``code`` is a stable identifier, set at the raise site.

    ``column``, when set, names the offending column; it is written at the raise site too, never
    read from the message.
    """

    def __init__(self, code: str, message: str, *, column: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.column = column


def _ids(values, limit: int = 5) -> str:
    unique = list(dict.fromkeys(str(v) for v in values))
    suffix = f" (+{len(unique) - limit} more)" if len(unique) > limit else ""
    return ", ".join(unique[:limit]) + suffix


def _required(mode: str) -> tuple[str, ...]:
    if mode == "full":
        return REQUIRED_COLUMNS
    if mode == "training":
        return (*TRAINING_COLUMNS, "label", "marking")
    if mode == "serving":
        return TRAINING_COLUMNS
    raise ValueError(f"unknown validation mode: {mode!r}")


def _is_integer_like(value) -> bool:
    """An integer, or a float with no fractional part; never a bool or a string."""
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, (int, np.integer)):
        return True
    return (
        isinstance(value, (float, np.floating)) and bool(np.isfinite(value)) and value == int(value)
    )


def validate_ledger(
    df: pd.DataFrame, mode: Literal["full", "training", "serving"] = "full"
) -> None:
    """Raise ``DataValidationError`` if ``df`` is malformed; return None otherwise.

    Validation rejects badly formed data, never suspicious data: fraud indicators are reported
    by ``ledger_alerts`` instead. ``mode="full"`` needs every column of ``REQUIRED_COLUMNS``;
    ``mode="training"`` needs ``TRAINING_COLUMNS`` plus ``label`` and ``marking``, and also
    checks that the whole extract balances. ``mode="serving"`` needs only ``TRAINING_COLUMNS``
    (an unlabelled API entry): the per-entry rules apply, the extract balance and the
    label/marking checks do not. Suspicious but well-formed data is never rejected here: see
    ``ledger_alerts``. Rejection means the extract needs reconciliation; keep it, do not delete it.
    """
    required = _required(mode)

    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise DataValidationError(
            "column_missing", f"missing required column(s): {', '.join(missing_cols)}"
        )

    if len(df) == 0:
        raise DataValidationError("extract_empty", "the ledger has no lines")

    for col in required:
        if col in _NULLABLE_COLUMNS:
            continue
        missing = df[col].isna()
        if col in _IDENTIFIER_COLUMNS:
            missing |= df[col].astype("string").str.strip() == ""
        if missing.any():
            raise DataValidationError("value_missing", f"column {col}: missing value(s)")

    if not df["gl_account"].map(_is_integer_like).all():
        raise DataValidationError(
            "value_type_invalid", "column gl_account: values must be integers"
        )

    amount = df["amount"]
    if not pd.api.types.is_numeric_dtype(amount) or pd.api.types.is_bool_dtype(amount):
        raise DataValidationError("amount_invalid", "column amount: must be numeric")
    # Promote before any arithmetic: narrow integer dtypes wrap around on multiplication.
    value = amount.astype("float64")
    finite = np.isfinite(value)
    out_of_range = (value < MIN_AMOUNT) | (value > MAX_AMOUNT) | ~finite
    scaled = (value * 100).where(~out_of_range, 0.0)
    cents = pd.Series(np.rint(scaled), index=df.index)
    off_grid = (scaled - cents).abs() > 1e-6
    bad = off_grid | out_of_range
    if bad.any():
        raise DataValidationError(
            "amount_invalid",
            "column amount: must be between 0.01 and 10,000,000 with at most 2 decimals "
            f"(entries: {_ids(df.loc[bad, 'posting_id'])})",
        )
    cents = cents.astype("int64")

    flags = df["cd_flag"]
    bad = ~flags.isin(["D", "C"])
    if bad.any():
        raise DataValidationError(
            "cd_flag_invalid",
            f"column cd_flag: only 'D' or 'C' allowed (entries: {_ids(df.loc[bad, 'posting_id'])})",
        )

    sides = pd.crosstab(df["posting_id"], flags).reindex(columns=["D", "C"], fill_value=0)
    one_sided = sides[(sides["D"] == 0) | (sides["C"] == 0)].index
    if len(one_sided):
        raise DataValidationError(
            "entry_one_sided",
            f"entry without both a debit and a credit line: {_ids(one_sided)}",
        )

    signed = cents.where(flags == "D", -cents)
    per_entry = signed.groupby(df["posting_id"]).sum()
    unbalanced = per_entry[per_entry.abs() > 1].index
    if len(unbalanced):
        raise DataValidationError(
            "entry_unbalanced",
            f"entry debits differ from credits by more than 0.01: {_ids(unbalanced)}",
        )

    if mode == "training" and abs(int(signed.sum())) > 1:
        raise DataValidationError(
            "extract_unbalanced",
            "extract: total debits differ from total credits by more than 0.01",
        )

    if mode == "full":
        expected = df["gl_account"].map(CHART_OF_ACCOUNTS)
        wrong = expected.notna() & (df["gl_account_name"] != expected)
        if wrong.any():
            raise DataValidationError(
                "account_name_mismatch",
                "column gl_account_name: does not match the name of a known account "
                f"(accounts: {_ids(df.loc[wrong, 'gl_account'])})",
            )
        for col, domain in _JET_DOMAINS.items():
            if not df[col].isin(domain).all():
                raise DataValidationError(
                    "flag_invalid", f"column {col}: only {list(domain)} allowed"
                )
        for col in _IDENTIFIER_COLUMNS:
            if not df[col].map(lambda v: isinstance(v, str)).all():
                raise DataValidationError(
                    "value_type_invalid", f"column {col}: values must be strings"
                )

    _validate_dates(df)

    tax = df["tax_rate"]
    if not pd.api.types.is_numeric_dtype(tax) or ((tax < 0) | (tax > 1)).any():
        raise DataValidationError("tax_rate_invalid", "column tax_rate: must be within [0, 1]")

    if mode == "serving":
        return

    label, marking = df["label"], df["marking"]
    if not label.isin([0, 1]).all():
        raise DataValidationError("label_invalid", "column label: only 0 or 1 allowed")
    if not marking.isin(range(MARKING_MAX + 1)).all():
        raise DataValidationError(
            "label_invalid", f"column marking: only 0 to {MARKING_MAX} allowed"
        )
    mismatch = (label == 1) != (marking > 0)
    if mismatch.any():
        raise DataValidationError(
            "label_marking_mismatch",
            "label must be 1 exactly when marking > 0 "
            f"(entries: {_ids(df.loc[mismatch, 'posting_id'])})",
        )


def _validate_dates(df: pd.DataFrame) -> None:
    for col in _DATE_COLUMNS:
        if not pd.api.types.is_datetime64_any_dtype(df[col]):
            raise DataValidationError(
                "date_incoherent", f"column {col}: must be a datetime", column=col
            )
        if df[col].dt.tz is not None:
            raise DataValidationError(
                "date_incoherent", f"column {col}: must be timezone-naive", column=col
            )
    posting = df["posting_date"].dt.normalize()
    document = df["document_date"].dt.normalize()
    entered = df["entered_date"]
    out_of_year = ~posting.dt.year.isin(FISCAL_YEARS)
    if out_of_year.any():
        raise DataValidationError(
            "date_incoherent",
            f"column posting_date: outside fiscal years {FISCAL_YEARS[0]}-{FISCAL_YEARS[-1]} "
            f"(entries: {_ids(df.loc[out_of_year, 'posting_id'])})",
            column="posting_date",
        )
    bad = document > posting
    if bad.any():
        raise DataValidationError(
            "date_incoherent",
            "column document_date: after posting_date "
            f"(entries: {_ids(df.loc[bad, 'posting_id'])})",
            column="document_date",
        )
    bad = entered.dt.normalize() < document
    if bad.any():
        raise DataValidationError(
            "date_incoherent",
            "column entered_date: before document_date "
            f"(entries: {_ids(df.loc[bad, 'posting_id'])})",
            column="entered_date",
        )


def ledger_alerts(df: pd.DataFrame) -> pd.DataFrame:
    """Fraud indicators to examine, one row per (entry, alert); never rejects.

    These are indicators the auditor wants to look at (PCAOB AS 2401.61; ISA 240 Revised A144),
    so the entries are kept and flagged instead of rejected: dropping them would remove exactly
    the entries a journal entry test exists to find. Codes: ``user_unknown`` (user outside
    ``KNOWN_USERS``), ``text_missing`` (empty or blank ``text`` on any line),
    ``entered_after_year_end`` (entered in a later calendar year than the posting date),
    ``account_unknown`` (account outside ``CHART_OF_ACCOUNTS``, AS 2401.61: unrelated, unusual
    or seldom-used accounts), ``line_duplicate`` (lines identical in every ledger field, extra columns ignored; DIB has no
    line ID, so identical lines can be genuine postings, but duplicates are a red flag).
    Never raises on validated input; a frame missing a column it needs raises
    ``DataValidationError`` (``column_missing``).
    """
    needed = ("posting_id", "user", "text", "entered_date", "posting_date", "gl_account")
    absent = [c for c in needed if c not in df.columns]
    if absent:
        raise DataValidationError(
            "column_missing", f"missing column(s) needed for alerts: {', '.join(absent)}"
        )
    found: list[pd.DataFrame] = []

    def add(mask: pd.Series, code: str) -> None:
        ids = df.loc[mask, "posting_id"].drop_duplicates()
        found.append(pd.DataFrame({"posting_id": ids, "code": code}))

    add(~df["user"].isin(KNOWN_USERS), "user_unknown")
    add(df["text"].isna() | (df["text"].astype("string").str.strip() == ""), "text_missing")
    entered_year = pd.to_datetime(df["entered_date"], errors="coerce").dt.year
    posting_year = pd.to_datetime(df["posting_date"], errors="coerce").dt.year
    add(entered_year > posting_year, "entered_after_year_end")
    add(~df["gl_account"].isin(list(CHART_OF_ACCOUNTS)), "account_unknown")
    # A line is defined by the ledger fields only; extra metadata columns never count.
    line_fields = [c for c in REQUIRED_COLUMNS if c in df.columns]
    add(df.duplicated(subset=line_fields, keep=False), "line_duplicate")

    return pd.concat(found, ignore_index=True)[list(_ALERT_COLUMNS)]


_ALERT_COLUMNS = ("posting_id", "code")
