"""Frontend: score one journal entry, or build a risk-based sample, through the Model API."""

import math
import os

import httpx
from api_contract import (
    AUDITED_PERIOD,
    FIELD_REQUIRED_CODE,
    FIELD_REQUIRED_MESSAGE,
    PAPER_INTEGRITY_CODE,
    PAPER_INTEGRITY_MESSAGE,
    POSTING_ID_CONFLICT_CODE,
    POSTING_ID_CONFLICT_MESSAGE,
    POSTING_ID_UNKNOWN_CODE,
    POSTING_ID_UNKNOWN_MESSAGE,
    SAMPLING_UNAVAILABLE_CODE,
    SAMPLING_UNAVAILABLE_MESSAGE,
    message_for,
)
from display import visible_text
from flask import Flask, Response, abort, redirect, render_template, request, url_for

DEFAULT_API_URL = "http://api:8000"
TIMEOUT_SECONDS = 5.0
HEADER_FIELDS = ("posting_id", "posting_date", "document_date", "entered_date", "user", "text")
BAND_LABELS = {"low": "Low risk", "review": "Review", "high": "High risk"}
MAX_CONTRIBUTIONS = 3
LINE_KEYS = ("gl_account", "amount", "cd_flag", "tax_rate")
DEFAULT_LINES = [
    {"gl_account": "", "amount": "", "cd_flag": "D", "tax_rate": "0"},
    {"gl_account": "", "amount": "", "cd_flag": "C", "tax_rate": "0"},
]


SAMPLE_FIELDS = ("period_start", "period_end", "k")


class ServiceUnavailable(Exception):
    """Network failure, 5xx, or an answer that does not follow the contract."""


class ModelNotReady(Exception):
    """The model API answered 503."""


class SamplingUnavailable(Exception):
    """The model API answered 503 ``sampling_unavailable``: a model is served, not a warm-up."""


def _number(raw: str, cast):
    """Cast a form value; keep the raw text when it is not a number so the API reports it."""
    try:
        value = cast(raw)
    except ValueError:
        return raw
    # nan/inf cannot be sent as JSON; let the API report them as not numeric.
    # Integers (accounts) can be arbitrarily long: pass them through for the API to validate.
    if isinstance(value, float) and not math.isfinite(value):
        return raw
    return value


def read_form(form) -> tuple[dict, list[dict]]:
    header = {name: form.get(name, "").strip() for name in HEADER_FIELDS}
    columns = [form.getlist(key) for key in LINE_KEYS]
    lines = [dict(zip(LINE_KEYS, row, strict=True)) for row in zip(*columns, strict=False)]
    return header, lines or [dict(line) for line in DEFAULT_LINES]


def build_payload(header: dict, lines: list[dict]) -> dict:
    payload = {name: value for name, value in header.items() if value}
    entered = payload.get("entered_date", "")
    if len(entered) == 16:  # datetime-local sends no seconds
        payload["entered_date"] = entered + ":00"
    payload["user"] = header["user"]
    payload["text"] = header["text"]
    out_lines = []
    for line in lines:
        item = {}
        if line["gl_account"].strip():
            item["gl_account"] = _number(line["gl_account"].strip(), int)
        if line["amount"].strip():
            # Exactly as typed: the API reads amounts as exact decimals; a float would round.
            item["amount"] = line["amount"].strip()
        if line["cd_flag"].strip():
            item["cd_flag"] = line["cd_flag"].strip()
        item["tax_rate"] = _number(line["tax_rate"].strip() or "0", float)
        out_lines.append(item)
    payload["lines"] = out_lines
    return payload


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_score(value) -> bool:
    is_number = isinstance(value, int | float) and not isinstance(value, bool)
    # Range first: math.isfinite(10**309) raises OverflowError converting it to float.
    return is_number and 0 <= value <= 1 and math.isfinite(value)


def _is_number(value) -> bool:
    is_number = isinstance(value, int | float) and not isinstance(value, bool)
    try:
        return is_number and math.isfinite(value)
    except OverflowError:
        return False


def shown_value(feature: str, value: float, indicator: bool = False) -> str | None:
    """A positive indicator or a number in words; zero indicators already use fact labels."""
    if indicator:
        return "yes" if value == 1 else None
    if feature == "amount_pct_in_account":
        return f"{value:.1%}"
    if feature == "posting_hour":
        return f"{int(value):02d}:00"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def valid_contributions(raw) -> list[dict] | None:
    """The ``contributions`` of a 200 answer: ``None`` (absent or null) or at most 3 items, each
    with a label, a number and a positive contribution; anything else is unavailable."""
    if raw is None:
        return None
    if not isinstance(raw, list) or len(raw) > MAX_CONTRIBUTIONS:
        raise ServiceUnavailable
    shown = []
    for item in raw:
        if not isinstance(item, dict):
            raise ServiceUnavailable
        feature, label = item.get("feature"), item.get("label")
        value, contribution = item.get("value"), item.get("contribution")
        if not (isinstance(feature, str) and isinstance(label, str) and label.strip()):
            raise ServiceUnavailable
        if feature.startswith("user_") and feature != "user_unknown":
            raise ServiceUnavailable
        if not (_is_number(value) and _is_number(contribution) and contribution > 0):
            raise ServiceUnavailable
        indicator = item.get("indicator")
        if type(indicator) is not bool or (indicator and value not in (0, 1)):
            raise ServiceUnavailable
        shown.append({"label": label, "value": shown_value(feature, value, indicator)})
    return shown


def valid_paper(body) -> dict:
    """The working paper of a 200 answer, checked field by field; anything odd is unavailable."""
    text_fields = ("created_at", "period_start", "period_end", "model_version", "run_id")
    try:
        if not _is_int(body["id"]) or not _is_int(body["k"]) or not _is_int(body["population"]):
            raise ServiceUnavailable
        if not all(isinstance(body[name], str) for name in (*text_fields, "data_hash")):
            raise ServiceUnavailable
        selected = []
        for entry in body["selected"]:
            reasons = entry["reasons"]
            if not (
                _is_int(entry["rank"])
                and isinstance(entry["posting_id"], str)
                and _is_score(entry["score"])
                and isinstance(reasons, list)
                and all(isinstance(r["code"], str) and isinstance(r["text"], str) for r in reasons)
            ):
                raise ServiceUnavailable
            selected.append(
                {
                    "rank": entry["rank"],
                    "posting_id": entry["posting_id"],
                    "percent": f"{float(entry['score']) * 100:.1f}%",
                    "reasons": [r["text"] for r in reasons],
                }
            )
    except (KeyError, TypeError, AttributeError):
        raise ServiceUnavailable from None
    paper = {name: body[name] for name in ("id", "k", "population", "data_hash", *text_fields)}
    return {**paper, "selected": selected}


def _error_code(response: httpx.Response) -> object:
    """The ``code`` of an error answer, or None when the body has none."""
    try:
        body = response.json()
    except ValueError:
        return None
    return body.get("code") if isinstance(body, dict) else None


def sample_payload(form) -> dict:
    """The /sample body: dates and K as typed (the API checks them); an empty K is left out."""
    payload = {name: form.get(name, "").strip() for name in SAMPLE_FIELDS}
    if not payload["k"]:
        del payload["k"]
    return payload


def create_app(api_url: str | None = None, transport: httpx.BaseTransport | None = None) -> Flask:
    app = Flask(__name__)
    app.jinja_env.filters["visible"] = visible_text  # autoescape still applies after it
    base_url = api_url or os.environ.get("API_URL", DEFAULT_API_URL)
    http = httpx.Client(base_url=base_url, timeout=TIMEOUT_SECONDS, transport=transport)

    def check_health() -> None:
        """Return when ready; warming only for 200 + not_ready, anything else odd is unavailable."""
        try:
            response = http.get("/health")
            status = response.json().get("status") if response.status_code == 200 else None
        except (httpx.HTTPError, ValueError, AttributeError):
            raise ServiceUnavailable from None
        if status == "not_ready":
            raise ModelNotReady
        if status != "ready":
            raise ServiceUnavailable

    def valid_result(body: dict) -> dict:
        value, band = body["score"], body["band"]
        is_number = isinstance(value, int | float) and not isinstance(value, bool)
        # Range first: 0 <= int <= 1 is exact for any int, while math.isfinite(10**309)
        # raises OverflowError converting it to float.
        if not is_number or not 0 <= value <= 1 or not math.isfinite(value):
            raise ServiceUnavailable
        if not isinstance(band, str) or band not in BAND_LABELS:
            raise ServiceUnavailable
        posting_id = body["posting_id"]
        if not isinstance(posting_id, str) or not posting_id.strip():
            raise ServiceUnavailable
        contributions = valid_contributions(body.get("contributions"))
        user_factors_withheld = body.get("user_factors_withheld", False)
        if isinstance(body.get("contributions"), list) and type(user_factors_withheld) is not bool:
            raise ServiceUnavailable
        return {
            "posting_id": posting_id,
            "score": float(value),
            "band": band,
            "model_version": body.get("model_version"),
            "has_explanation_field": "contributions" in body,
            "contributions": contributions,
            "user_factors_withheld": user_factors_withheld,
        }

    def score(payload: dict) -> tuple[dict | None, list[dict]]:
        try:
            response = http.post("/score", params={"explain": "true"}, json=payload)
        except httpx.HTTPError:
            raise ServiceUnavailable from None
        if response.status_code == 503:
            raise ModelNotReady
        try:
            body = response.json()
            if response.status_code == 200:
                return valid_result(body), []
            if response.status_code == 409:
                codes = [e.get("code") for e in body["errors"] if isinstance(e, dict)]
                if POSTING_ID_CONFLICT_CODE in codes:
                    return None, [(POSTING_ID_CONFLICT_CODE, "posting_id")]
            if response.status_code == 422:
                found = [
                    (e.get("code"), str(e.get("field", "")))
                    for e in body["errors"]
                    if isinstance(e, dict)
                ]
                return None, found or [(None, "")]
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
        raise ServiceUnavailable

    def placed_errors(raw: list, row_count: int, header: dict) -> tuple[dict, list]:
        """Messages keyed by field; fields with no input on the page go to a general list."""
        known = set(HEADER_FIELDS) | {"lines"}
        known |= {f"lines.{i}.{k}" for i in range(row_count) for k in LINE_KEYS}
        by_field: dict[str, list[str]] = {}
        general: list[str] = []
        for code, field in raw:
            if code == "field_invalid" and field in HEADER_FIELDS and not header[field].strip():
                code = FIELD_REQUIRED_CODE
            if code == FIELD_REQUIRED_CODE:
                message = FIELD_REQUIRED_MESSAGE
            elif code == POSTING_ID_CONFLICT_CODE:
                message = POSTING_ID_CONFLICT_MESSAGE
            else:
                message = message_for(code)
            target = by_field.setdefault(field, []) if field in known else general
            if message not in target:
                target.append(message)
        return by_field, general

    @app.route("/", methods=["GET", "POST"])
    def index():
        context = {
            "header": {name: "" for name in HEADER_FIELDS},
            "lines": [dict(line) for line in DEFAULT_LINES],
            "errors": {},
            "general_errors": [],
            "result": None,
            "banner": None,
            "disabled": False,
        }
        if request.method == "POST":
            context["header"], context["lines"] = read_form(request.form)
        try:
            check_health()
            if request.method == "POST":
                payload = build_payload(context["header"], context["lines"])
                result, raw_errors = score(payload)
                if result:
                    result["label"] = BAND_LABELS.get(result["band"], result["band"])
                    result["percent"] = f"{result['score'] * 100:.1f}%"
                    context["result"] = result
                else:
                    context["errors"], context["general_errors"] = placed_errors(
                        raw_errors, len(context["lines"]), context["header"]
                    )
        except ModelNotReady:
            context["banner"] = "warming"
            context["disabled"] = True
        except ServiceUnavailable:
            context["banner"] = "unavailable"
        period_start, period_end = AUDITED_PERIOD
        return render_template(
            "score.html", period_start=period_start, period_end=period_end, **context
        )

    @app.get("/feedback/recorded")
    def feedback_recorded():
        return render_template("feedback.html", saved=True)

    @app.post("/feedback")
    def feedback():
        payload = {
            name: request.form.get(name, "") for name in ("posting_id", "decision", "reason")
        }
        messages = []
        try:
            response = http.post("/feedback", json=payload)
            if response.status_code == 201:
                return redirect(url_for("feedback_recorded"), code=303)
            elif response.status_code in (404, 422):
                for item in response.json()["errors"]:
                    code = item["code"]
                    if code == POSTING_ID_UNKNOWN_CODE:
                        messages.append(POSTING_ID_UNKNOWN_MESSAGE)
                    else:
                        messages.append(f"{item['field']}: {message_for(code)}")
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            pass
        if not messages:
            messages.append("Could not confirm feedback was recorded. Please check the service.")
        return render_template("feedback.html", **payload, saved=False, messages=messages)

    def build_sample(payload: dict) -> tuple[dict | None, list]:
        try:
            response = http.post("/sample", json=payload)
        except httpx.HTTPError:
            raise ServiceUnavailable from None
        if response.status_code == 503:
            if _error_code(response) == SAMPLING_UNAVAILABLE_CODE:
                raise SamplingUnavailable
            raise ModelNotReady
        try:
            body = response.json()
        except ValueError:
            raise ServiceUnavailable from None
        if response.status_code == 200:
            return valid_paper(body), []
        if response.status_code == 422:
            try:
                found = [
                    (e.get("code"), str(e.get("field", "")))
                    for e in body["errors"]
                    if isinstance(e, dict)
                ]
            except (KeyError, TypeError, AttributeError):
                raise ServiceUnavailable from None
            return None, found or [(None, "")]
        raise ServiceUnavailable

    @app.route("/sample", methods=["GET", "POST"])
    def sample():
        context = {
            "form": {name: "" for name in SAMPLE_FIELDS},
            "errors": {},
            "general_errors": [],
            "paper": None,
            "banner": None,
            "disabled": False,
        }
        if request.method == "POST":
            context["form"] = {name: request.form.get(name, "") for name in SAMPLE_FIELDS}
        try:
            check_health()
            if request.method == "POST":
                paper, raw_errors = build_sample(sample_payload(request.form))
                if paper:
                    context["paper"] = paper
                else:
                    by_field: dict[str, list[str]] = {}
                    for code, field in raw_errors:
                        message = message_for(code)
                        if field in SAMPLE_FIELDS:
                            target = by_field.setdefault(field, [])
                        else:
                            target = context["general_errors"]
                        if message not in target:
                            target.append(message)
                    context["errors"] = by_field
        except SamplingUnavailable:
            context["banner"] = "sampling_unavailable"
        except ModelNotReady:
            context["banner"] = "warming"
            context["disabled"] = True
        except ServiceUnavailable:
            context["banner"] = "unavailable"
        period_start, period_end = AUDITED_PERIOD
        return render_template(
            "sample.html",
            sampling_unavailable_message=SAMPLING_UNAVAILABLE_MESSAGE,
            period_start=period_start,
            period_end=period_end,
            **context,
        )

    @app.route("/sample/<int:paper_id>.md")
    def sample_markdown(paper_id: int):
        """The paper's Markdown, fetched from the API (the browser cannot reach the API)."""
        try:
            response = http.get(f"/sample/{paper_id}.md")
        except httpx.HTTPError:
            abort(502)
        if response.status_code == 404:
            abort(404)
        if response.status_code == 500 and _error_code(response) == PAPER_INTEGRITY_CODE:
            return Response(PAPER_INTEGRITY_MESSAGE, status=500, mimetype="text/plain")
        if response.status_code != 200:
            abort(502)
        return Response(
            response.text,
            mimetype="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="working-paper-{paper_id}.md"'},
        )

    return app


app = create_app()
