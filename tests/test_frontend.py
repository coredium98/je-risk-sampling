"""Frontend tests, run against stub APIs (httpx.MockTransport): no network, no jerisk import."""

import json

import httpx
import pytest
from api_contract import ERROR_CODES, ERROR_MESSAGES
from app import create_app

HEADER = {
    "posting_id": "JE-1",
    "posting_date": "2026-03-31",
    "document_date": "2026-03-30",
    "entered_date": "2026-03-31T10:15",
    "user": "JSMITH",
    "text": "Accrual March",
}


def make_form(*lines, **overrides):
    """Build form data; each line is (gl_account, amount, cd_flag, tax_rate)."""
    return {
        **HEADER,
        **overrides,
        "gl_account": [line[0] for line in lines],
        "amount": [line[1] for line in lines],
        "cd_flag": [line[2] for line in lines],
        "tax_rate": [line[3] for line in lines],
    }


VALID_FORM = make_form(("400000", "100.00", "D", "0"), ("200000", "100.00", "C", "0"))
NEG_AMOUNT_FORM = make_form(("400000", "-5", "D", "0"), ("200000", "-5", "C", "0"))
HUGE_AMOUNT_FORM = make_form(("400000", "10000001", "D", "0"), ("200000", "10000001", "C", "0"))
ONE_LINE_FORM = make_form(("400000", "100", "D", "0"))
UNBALANCED_FORM = make_form(("400000", "100", "D", "0"), ("200000", "90", "C", "0"))


def post_form(app, form):
    return client(app).post("/", data=form)


def client(app):
    return app.test_client()


def ready_health():
    return httpx.Response(200, json={"status": "ready", "model_version": "v1"})


def make_app(handler):
    return create_app(api_url="http://api.test", transport=httpx.MockTransport(handler))


def contract_errors(payload):
    """Apply the documented validation contract to a posted /score body."""
    errors = []
    lines = payload["lines"]
    for i, line in enumerate(lines):
        amount = line["amount"]
        if isinstance(amount, str):
            errors.append(("amount_not_numeric", f"lines.{i}.amount"))
        elif amount <= 0:
            errors.append(("amount_not_positive", f"lines.{i}.amount"))
        elif amount > 10_000_000:
            errors.append(("amount_too_large", f"lines.{i}.amount"))
    if errors:
        return errors
    sides = {line["cd_flag"] for line in lines}
    if len(lines) < 2:
        errors.append(("too_few_lines", "lines"))
    elif sides != {"D", "C"}:
        errors.append(("entry_one_sided", "lines"))
    else:
        debits = sum(line["amount"] for line in lines if line["cd_flag"] == "D")
        credits = sum(line["amount"] for line in lines if line["cd_flag"] == "C")
        if abs(debits - credits) > 0.005:
            errors.append(("entry_unbalanced", "lines"))
    return errors


@pytest.fixture
def app_with_api_stub():
    seen = []

    def handler(request):
        if request.url.path == "/health":
            return ready_health()
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"posting_id": "JE-1", "score": 0.4213, "band": "review", "model_version": "v1"},
        )

    app = make_app(handler)
    app.posted = seen
    return app


@pytest.fixture
def app_with_contract_stub():
    def handler(request):
        if request.url.path == "/health":
            return ready_health()
        found = contract_errors(json.loads(request.content))
        if found:
            body = {"errors": [{"code": c, "field": f, "message": "x"} for c, f in found]}
            return httpx.Response(422, json=body)
        return httpx.Response(
            200, json={"posting_id": "JE-1", "score": 0.9, "band": "high", "model_version": "v1"}
        )

    return make_app(handler)


@pytest.fixture
def app_with_api_not_ready():
    def handler(request):
        return httpx.Response(200, json={"status": "not_ready", "model_version": None})

    return make_app(handler)


def test_shows_score_and_band(app_with_api_stub):
    html = post_form(app_with_api_stub, VALID_FORM).text
    assert "Risk score" in html and "Review" in html
    assert "42.1%" in html and "v1" in html
    payload = app_with_api_stub.posted[0]
    assert payload["entered_date"] == "2026-03-31T10:15:00"
    assert payload["lines"][0] == {
        "gl_account": 400000,
        "amount": 100.0,
        "cd_flag": "D",
        "tax_rate": 0.0,
    }


@pytest.mark.parametrize(
    "form,message",
    [
        (NEG_AMOUNT_FORM, "Amount must be greater than 0"),
        (HUGE_AMOUNT_FORM, "Amount must be at most 10,000,000"),
        (ONE_LINE_FORM, "An entry needs at least one debit and one credit line"),
        (UNBALANCED_FORM, "Debits and credits must balance"),
    ],
)
def test_shows_field_error(app_with_contract_stub, form, message):
    html = post_form(app_with_contract_stub, form).text
    assert message in html and "Traceback" not in html
    assert "Risk score" not in html


def test_unknown_error_code_falls_back_to_field_invalid():
    def handler(request):
        if request.url.path == "/health":
            return ready_health()
        body = {"errors": [{"code": "brand_new_code", "field": "user", "message": "Amount must be"}]}
        return httpx.Response(422, json=body)

    html = post_form(make_app(handler), VALID_FORM).text
    assert "Please check this field" in html
    assert "Amount must be" not in html


def test_message_text_from_api_is_never_used():
    def handler(request):
        if request.url.path == "/health":
            return ready_health()
        body = {"errors": [{"code": "amount_not_positive", "field": "lines.0.amount",
                            "message": "SERVER WORDING"}]}
        return httpx.Response(422, json=body)

    html = post_form(make_app(handler), VALID_FORM).text
    assert "Amount must be greater than 0" in html and "SERVER WORDING" not in html


def test_connection_error_shows_unavailable_banner():
    def handler(request):
        raise httpx.ConnectError("boom", request=request)

    html = post_form(make_app(handler), VALID_FORM).text
    assert "The scoring service is unavailable, please retry" in html
    assert "Traceback" not in html


def test_server_error_shows_unavailable_banner():
    def handler(request):
        if request.url.path == "/health":
            return ready_health()
        return httpx.Response(500, text="oops")

    html = post_form(make_app(handler), VALID_FORM).text
    assert "The scoring service is unavailable, please retry" in html


def test_score_503_shows_warming_up_and_disables_form():
    def handler(request):
        if request.url.path == "/health":
            return ready_health()
        return httpx.Response(503, json={"detail": "not ready"})

    html = post_form(make_app(handler), VALID_FORM).text
    assert "Model warming up" in html and "disabled" in html


def test_warming_up_when_not_ready(app_with_api_not_ready):
    html = client(app_with_api_not_ready).get("/").text
    assert "Model warming up" in html and "disabled" in html


def test_initial_form_has_debit_and_credit_lines_and_add_button(app_with_api_stub):
    html = client(app_with_api_stub).get("/").text
    assert html.count('name="gl_account"') == 2
    assert "Add line" in html
    assert 'value="D" selected' in html and 'value="C" selected' in html


def test_error_messages_cover_exactly_the_error_codes():
    assert set(ERROR_MESSAGES) == set(ERROR_CODES)
    assert len(ERROR_CODES) == 8


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf", "1e999"])
def test_non_finite_amount_is_reported_not_a_server_error(app_with_contract_stub, raw):
    form = make_form(("400000", raw, "D", "0"), ("200000", "100", "C", "0"))
    response = post_form(app_with_contract_stub, form)
    assert response.status_code == 200
    assert "Amount must be a number" in response.text


def test_non_finite_tax_rate_does_not_crash(app_with_api_stub):
    form = make_form(("400000", "100", "D", "nan"), ("200000", "100", "C", "1e999"))
    assert post_form(app_with_api_stub, form).status_code == 200
    assert app_with_api_stub.posted[0]["lines"][0]["tax_rate"] == "nan"


@pytest.mark.parametrize("errors", [[], ["junk", 3], [{"field": None}]])
def test_empty_or_malformed_422_shows_general_message(errors):
    def handler(request):
        if request.url.path == "/health":
            return ready_health()
        return httpx.Response(422, json={"errors": errors})

    html = post_form(make_app(handler), VALID_FORM).text
    assert "Please check this field" in html


def test_model_version_line_omitted_when_null():
    def handler(request):
        if request.url.path == "/health":
            return ready_health()
        body = {"posting_id": "JE-1", "score": 0.1, "band": "low", "model_version": None}
        return httpx.Response(200, json=body)

    html = post_form(make_app(handler), VALID_FORM).text
    assert "Low risk" in html and "Model version" not in html
