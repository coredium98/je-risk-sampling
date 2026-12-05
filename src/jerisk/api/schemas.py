"""Request and response schemas of the Model API, and its 422 error contract.

Every validation failure is answered with ``{"errors": [{"code", "field", "message"}]}``. The
codes are the frontend's contract (``frontend/api_contract.py::ERROR_CODES``). Each code is
written out where it is raised, either as the type of a ``PydanticCustomError`` or as a value
of an explicit mapping; a code is never derived from a message text.

Two layers validate an entry:

1. Pydantic (this module): the shape of the request and the line rules, raising the contract
   codes itself.
2. ``jerisk.data.schema.validate_ledger(mode="serving")``: the Task 1b ledger rules, the same
   ones training applies except the extract balance. Its ``DataValidationError.code`` values
   are mapped to contract codes by ``LEDGER_ERRORS``.
"""

import json
import re
import unicodedata
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    Field,
    NaiveDatetime,
    ValidationError,
    ValidationInfo,
    field_validator,
)
from pydantic_core import PydanticCustomError

from jerisk.training.risk_model import MAX_ACCOUNT

# The 422 codes, equal to the frontend's ERROR_CODES. The 409 code ``posting_id_conflict``
# (main.py) is deliberately not one of them: it is not a validation failure. ``period_empty`` is
# the one code of ``/sample`` (no stored entry in the period, raised in main.py); the other
# ``/sample`` checks answer ``field_invalid``.
API_ERROR_CODES = frozenset(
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

MIN_AMOUNT = Decimal("0.01")
MAX_AMOUNT = Decimal(10_000_000)
CENT = Decimal("0.01")
BALANCE_TOLERANCE_CENTS = 1  # debits and credits may differ by at most 0.01

# Demo thresholds, not calibrated review cut-offs.
REVIEW_THRESHOLD = 0.3
HIGH_THRESHOLD = 0.7


def band_for(score: float) -> Literal["low", "review", "high"]:
    """Band of a score: < 0.3 low, 0.3 to < 0.7 review, >= 0.7 high (demo thresholds)."""
    if score >= HIGH_THRESHOLD:
        return "high"
    if score >= REVIEW_THRESHOLD:
        return "review"
    return "low"


def _present(value, info: ValidationInfo):
    """A line field sent as null counts as missing, like an absent key."""
    if value is None:
        raise PydanticCustomError(
            "line_field_missing", "line field {field} is missing", {"field": info.field_name}
        )
    return value


def _not_bool(value, field: str, code: str):
    if isinstance(value, bool):
        raise PydanticCustomError(code, "{field} must be a number, not a boolean", {"field": field})
    return value


_DIGITS = re.compile(r"[0-9]+")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
# Naive local time: date, "T" or space, hours and minutes, optional seconds and fraction.
_ISO_DATETIME = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}(:[0-9]{2}(\.[0-9]{1,6})?)?"
)


class LineIn(BaseModel):
    gl_account: Annotated[int, Field(gt=0, lt=MAX_ACCOUNT)]
    amount: Decimal
    cd_flag: Literal["D", "C"]
    tax_rate: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]

    @field_validator("gl_account", "cd_flag", "tax_rate", mode="before")
    @classmethod
    def _required_and_not_bool(cls, value, info: ValidationInfo):
        value = _present(value, info)
        if info.field_name != "cd_flag":
            _not_bool(value, info.field_name, "field_invalid")
        if info.field_name == "gl_account" and (
            isinstance(value, float | Decimal)
            or (isinstance(value, str) and not _DIGITS.fullmatch(value))
        ):
            # An account number is a JSON integer or a string of ASCII digits only (no sign, no
            # spaces), never a decimal such as 3.4e3 or 3400.0, quoted or not.
            raise PydanticCustomError("field_invalid", "gl_account must be an integer")
        return value

    @field_validator("amount", mode="before")
    @classmethod
    def _amount(cls, value, info: ValidationInfo) -> Decimal:
        """Cents-only amount in [0.01, 10,000,000] (revision 5), returned with 2 decimals.

        The checks run in this order so that ``Decimal`` arithmetic only ever sees a finite
        number within the range (``quantize`` raises ``InvalidOperation`` on huge exponents):
        not a finite number, below 0.01, above 10,000,000, more than 2 decimals.
        """
        value = _present(value, info)
        _not_bool(value, "amount", "amount_not_numeric")
        not_numeric = PydanticCustomError("amount_not_numeric", "amount must be a finite number")
        try:
            if isinstance(value, UnrepresentableNumber):
                # Answered like the same token quoted: a huge integer is too large, a number
                # beyond Decimal's exponent range is not numeric (InvalidOperation below).
                number = Decimal(value.token)
            elif isinstance(value, float):
                number = Decimal(repr(value))  # shortest repr: 0.1 stays 0.1
            elif isinstance(value, int | str | Decimal):
                number = Decimal(value.strip() if isinstance(value, str) else value)
            else:
                raise not_numeric
        except (InvalidOperation, ValueError):
            raise not_numeric from None
        if not number.is_finite():  # NaN, sNaN, Infinity: never compared or quantized
            raise not_numeric
        if number < MIN_AMOUNT:  # covers 0, -0 and negatives
            raise PydanticCustomError("amount_not_positive", "amount must be at least 0.01")
        if number > MAX_AMOUNT:
            raise PydanticCustomError("amount_too_large", "amount must be at most 10,000,000")
        try:
            cents = number.quantize(CENT)  # safe: 0.01 <= number <= 10,000,000
        except InvalidOperation:
            raise not_numeric from None
        if number != cents:
            raise PydanticCustomError("amount_too_precise", "amount has more than 2 decimals")
        return cents


class JournalEntryIn(BaseModel):
    posting_id: str | None = None
    posting_date: date
    document_date: date
    entered_date: NaiveDatetime
    user: str
    text: str = ""
    lines: list[LineIn]

    @field_validator("posting_date", "document_date", "entered_date", mode="before")
    @classmethod
    def _dates_are_iso_text(cls, value, info: ValidationInfo):
        """Dates are ISO strings only, checked literally before Pydantic parses them.

        Pydantic would read a number, or a numeric string such as "0", as a Unix time.
        """
        pattern = _ISO_DATETIME if info.field_name == "entered_date" else _ISO_DATE
        if not isinstance(value, str) or not pattern.fullmatch(value):
            raise PydanticCustomError(
                "field_invalid", f"{info.field_name} must be an ISO date string"
            )
        return value

    @field_validator("posting_id")
    @classmethod
    def _posting_id_not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise PydanticCustomError("field_invalid", "posting_id must not be blank")
        return value

    @field_validator("lines")
    @classmethod
    def _entry_rules(cls, lines: list[LineIn]) -> list[LineIn]:
        if len(lines) < 2:
            raise PydanticCustomError(
                "too_few_lines", "an entry needs at least one debit and one credit line"
            )
        if {line.cd_flag for line in lines} != {"D", "C"}:
            raise PydanticCustomError(
                "entry_one_sided", "an entry needs at least one debit and one credit line"
            )
        cents = sum(int(line.amount * 100) * (1 if line.cd_flag == "D" else -1) for line in lines)
        if abs(cents) > BALANCE_TOLERANCE_CENTS:
            raise PydanticCustomError(
                "entry_unbalanced", "debits differ from credits by more than 0.01"
            )
        return lines


# working_papers.k is a Postgres integer; a digit string longer than this is refused unparsed.
MAX_SAMPLE_K = 2**31 - 1
_MAX_K_DIGITS = len(str(MAX_SAMPLE_K))


class FeedbackIn(BaseModel, extra="forbid"):
    posting_id: str
    decision: Literal["accept", "overrule"]
    reason: Annotated[str, Field(min_length=1, max_length=1000)]

    @field_validator("posting_id", "reason")
    @classmethod
    def _nonblank_database_text(cls, value: str, info: ValidationInfo) -> str:
        if not value.strip() or "\x00" in value:
            raise PydanticCustomError(
                "field_invalid", f"{info.field_name} must be nonblank text without NUL"
            )
        return value

    @field_validator("reason")
    @classmethod
    def _visible_reason(cls, value: str) -> str:
        visible = False
        for char in value:
            category = unicodedata.category(char)
            if category in {"Cc", "Cf"} and char not in "\r\n\t":
                raise PydanticCustomError(
                    "field_invalid", "reason contains a control or format character"
                )
            if category[0] in "LNPS":
                visible = True
        if not visible:
            raise PydanticCustomError("field_invalid", "reason must contain a visible character")
        return value


class SampleIn(BaseModel):
    """``POST /sample``: a period of posting dates (both included) and the sample size K.

    ``k`` omitted or null means 1% of the period's population, at least one entry.
    """

    period_start: date
    period_end: date
    k: Annotated[int, Field(ge=1, le=MAX_SAMPLE_K)] | None = None

    @field_validator("period_start", "period_end", mode="before")
    @classmethod
    def _dates_are_iso_text(cls, value, info: ValidationInfo):
        """Literal ISO dates only, as for ``/score``: a number is never read as a Unix time."""
        if not isinstance(value, str) or not _ISO_DATE.fullmatch(value):
            raise PydanticCustomError(
                "field_invalid", f"{info.field_name} must be an ISO date string"
            )
        return value

    @field_validator("period_end")
    @classmethod
    def _period_in_order(cls, value: date, info: ValidationInfo) -> date:
        start = info.data.get("period_start")
        if start is not None and start > value:
            raise PydanticCustomError("field_invalid", "period_end must not be before period_start")
        return value

    @field_validator("k", mode="before")
    @classmethod
    def _k_is_an_integer(cls, value):
        """A JSON integer or a string of ASCII digits, as for account numbers."""
        if value is None:
            return None
        if isinstance(value, bool | float | Decimal):  # UnrepresentableNumber is a float
            raise PydanticCustomError("field_invalid", "k must be an integer")
        if isinstance(value, str):
            if not _DIGITS.fullmatch(value):
                raise PydanticCustomError("field_invalid", "k must be an integer")
            if len(value.lstrip("0")) > _MAX_K_DIGITS:
                raise PydanticCustomError("field_invalid", f"k must be at most {MAX_SAMPLE_K}")
            return int(value)
        return value


class ContributionOut(BaseModel):
    """One feature that raised a score: its TreeSHAP contribution, in log-odds (not a percent)."""

    feature: str
    label: str
    indicator: bool
    value: float = Field(allow_inf_nan=False)
    contribution: float = Field(gt=0, allow_inf_nan=False)


class ScoreOut(BaseModel):
    """Up to three displayable upward factors in descending order when requested.

    An empty list means none qualified. Null means the requested model family has no
    attributions. The field is unset when no explanation was requested. For supported
    explanations, ``user_factors_withheld`` says whether a private user factor was in the raw
    top list.
    """

    posting_id: str
    score: float
    band: Literal["low", "review", "high"]
    model_version: str
    contributions: Annotated[list[ContributionOut], Field(max_length=3)] | None = None
    user_factors_withheld: bool | None = None


class HealthOut(BaseModel):
    status: Literal["ready", "not_ready"]
    model_version: str | None


# --- 422 contract -------------------------------------------------------------------------

# Codes raised by this module as PydanticCustomError types.
_CUSTOM_CODES = API_ERROR_CODES

# Task 1b serving-mode codes (``DataValidationError.code``) -> (contract code, field).
# ``DataValidationError`` carries no column, so each code maps to one fixed field. The Pydantic
# layer already rejects most of these; they stay mapped so a rule added to the validator later
# still answers in the contract. Anything absent here becomes ``field_invalid`` on "body".
LEDGER_ERRORS: dict[str, tuple[str, str]] = {
    "entry_one_sided": ("entry_one_sided", "lines"),
    "entry_unbalanced": ("entry_unbalanced", "lines"),
    "amount_invalid": ("field_invalid", "lines"),
    "cd_flag_invalid": ("field_invalid", "lines"),
    "tax_rate_invalid": ("field_invalid", "lines"),
    "value_type_invalid": ("field_invalid", "lines"),
    "value_missing": ("field_invalid", "lines"),
    # Fallback field only: the date rules set ``DataValidationError.column`` to the date at fault.
    "date_incoherent": ("field_invalid", "posting_date"),
}
LEDGER_FALLBACK = ("field_invalid", "body")

_FALLBACK_MESSAGE = "invalid value"


def error(code: str, field: str, message: str) -> dict:
    return {"code": code, "field": field, "message": message}


def pydantic_error(err: dict) -> dict:
    """One contract error from one Pydantic error (``RequestValidationError.errors()`` item)."""
    loc = [str(part) for part in err.get("loc", ())]
    if loc[:1] == ["body"]:
        loc = loc[1:]
    field = ".".join(loc) or "body"
    kind = err.get("type", "")
    message = err.get("msg") or _FALLBACK_MESSAGE
    if kind == "json_invalid":  # the body is not valid JSON: the whole body is at fault
        return error("field_invalid", "body", message)
    if kind in _CUSTOM_CODES:
        return error(kind, field, message)
    if kind == "missing" and len(loc) == 3 and loc[0] == "lines":
        return error("line_field_missing", field, f"line field {loc[2]} is missing")
    return error("field_invalid", field, message)


def ledger_error(code: str, message: str, column: str | None = None) -> dict:
    """Contract error of a ``DataValidationError``; its ``column``, when set, is the field."""
    contract_code, field = LEDGER_ERRORS.get(code, LEDGER_FALLBACK)
    return error(contract_code, column or field, message)


class EntryRejected(Exception):
    """A request body that fails the contract, already expressed as contract errors."""

    def __init__(self, errors: list[dict]):
        super().__init__(errors)
        self.errors = errors


class UnrepresentableNumber(float):
    """A JSON number token that ``Decimal`` or ``int`` cannot hold exactly.

    Two cases: a float token beyond ``Decimal``'s exponent range, and an integer token beyond
    Python's int-parsing digit limit. Its float value (``float(token)``: 0.0, ±inf or a rounded
    value) is what the same token sent quoted gives a float field, so ``tax_rate`` answers both
    forms alike; it is never a string, so ``posting_id`` and ``user`` reject it; it is never
    converted to a huge ``int`` (``int(Decimal)`` is quadratic in the digits). The amount
    validator reads ``token`` and answers like the quoted form.
    """

    token: str

    def __new__(cls, token: str) -> Self:
        number = super().__new__(cls, float(token))
        number.token = token
        return number


def _exact_float(token: str) -> Decimal | UnrepresentableNumber:
    """A JSON number token as an exact ``Decimal``, or ``UnrepresentableNumber`` if out of range."""
    try:
        return Decimal(token)
    except InvalidOperation:
        return UnrepresentableNumber(token)


def _exact_int(token: str) -> int | UnrepresentableNumber:
    """A JSON integer token; one beyond Python's int-parsing digit limit is ``UnrepresentableNumber``.

    It is never handed to a numeric field as a number (converting a huge ``Decimal`` to ``int``
    costs time quadratic in its digits), and a string field rejects it as a wrong type.
    """
    try:
        return int(token)
    except ValueError:
        return UnrepresentableNumber(token)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _decode(raw: bytes):
    """A raw JSON body with exact numbers; not JSON is ``field_invalid`` on ``body``."""
    try:
        return json.loads(
            raw, parse_float=_exact_float, parse_int=_exact_int, object_pairs_hook=_unique_object
        )
    except (ValueError, RecursionError) as exc:  # JSONDecodeError and UnicodeDecodeError
        raise EntryRejected([error("field_invalid", "body", f"body is not valid JSON: {exc}")])


def parse_feedback(raw: bytes) -> FeedbackIn:
    try:
        return FeedbackIn.model_validate(_decode(raw))
    except ValidationError as exc:
        raise EntryRejected([pydantic_error(e) for e in exc.errors()]) from None


def parse_sample(raw: bytes) -> SampleIn:
    """Validate a raw ``/sample`` body (same decoding and error contract as ``/score``)."""
    data = _decode(raw)
    try:
        return SampleIn.model_validate(data)
    except ValidationError as exc:
        raise EntryRejected([pydantic_error(e) for e in exc.errors()]) from None


def parse_entry(raw: bytes) -> JournalEntryIn:
    """Validate a raw ``/score`` body; JSON numbers are read as exact decimals.

    ``json.loads`` with ``_exact_float`` keeps every number token exact, so an amount such as
    ``1.00000000000000001`` reaches the cents check unrounded (a binary float would round it to
    1.0). A body that is not JSON, or not decodable text, is ``field_invalid`` on ``body``.
    """
    data = _decode(raw)
    try:
        return JournalEntryIn.model_validate(data)
    except ValidationError as exc:
        raise EntryRejected([pydantic_error(e) for e in exc.errors()]) from None
