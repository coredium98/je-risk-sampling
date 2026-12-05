"""Frontend tests, run against stub APIs (httpx.MockTransport): no network, no jerisk import."""

import json
import re
from decimal import Decimal, InvalidOperation

import httpx
import pytest
from api_contract import (
    AUDITED_PERIOD,
    ERROR_CODES,
    ERROR_MESSAGES,
    PAPER_INTEGRITY_MESSAGE,
    POSTING_ID_CONFLICT_CODE,
    POSTING_ID_CONFLICT_MESSAGE,
    SAMPLING_UNAVAILABLE_MESSAGE,
)
from app import create_app

HEADER = {
    "posting_id": "JE-1",
    "posting_date": "2024-03-31",
    "document_date": "2024-03-30",
    "entered_date": "2024-03-31T10:15",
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
TINY_AMOUNT_FORM = make_form(("400000", "0.001", "D", "0"), ("200000", "0.001", "C", "0"))
PRECISE_AMOUNT_FORM = make_form(("400000", "10.123", "D", "0"), ("200000", "10.123", "C", "0"))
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


def _decimal(amount):
    """The amount as the API reads it: an exact decimal, or None when not a finite number."""
    if isinstance(amount, bool):
        return None
    try:
        value = Decimal(repr(amount) if isinstance(amount, float) else str(amount).strip())
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def contract_errors(payload):
    """Apply the documented validation contract to a posted /score body (same order as the API)."""
    errors = []
    lines = payload["lines"]
    for i, line in enumerate(lines):
        amount = _decimal(line["amount"])
        if amount is None:
            errors.append(("amount_not_numeric", f"lines.{i}.amount"))
        elif amount < Decimal("0.01"):
            errors.append(("amount_not_positive", f"lines.{i}.amount"))
        elif amount > 10_000_000:
            errors.append(("amount_too_large", f"lines.{i}.amount"))
        elif amount != amount.quantize(Decimal("0.01")):
            errors.append(("amount_too_precise", f"lines.{i}.amount"))
    if errors:
        return errors
    sides = {line["cd_flag"] for line in lines}
    if len(lines) < 2:
        errors.append(("too_few_lines", "lines"))
    elif sides != {"D", "C"}:
        errors.append(("entry_one_sided", "lines"))
    else:
        # Integer cents: amounts already passed the 2-decimal check above.
        cents = {
            side: sum(int(_decimal(x["amount"]) * 100) for x in lines if x["cd_flag"] == side)
            for side in ("D", "C")
        }
        if abs(cents["D"] - cents["C"]) > 1:
            errors.append(("entry_unbalanced", "lines"))
    return errors


def _entry(debits, credits):
    lines = [{"gl_account": 1000, "amount": a, "cd_flag": "D"} for a in debits]
    lines += [{"gl_account": 2000, "amount": a, "cd_flag": "C"} for a in credits]
    return {"lines": lines}


@pytest.mark.parametrize(
    ("debits", "credits", "expected"),
    [
        ([1.01], [1.00], []),  # one cent: within the 0.01 tolerance (plan Task 6)
        ([0.10, 0.20], [0.30], []),  # sum of floats is 0.30000000000000004
        ([0.10, 0.20], [0.29], []),  # one cent after float summation
        ([1.02], [1.00], [("entry_unbalanced", "lines")]),  # two cents: rejected
    ],
)
def test_stub_balance_tolerance_in_cents(debits, credits, expected):
    assert contract_errors(_entry(debits, credits)) == expected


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
    assert payload["entered_date"] == "2024-03-31T10:15:00"
    assert payload["lines"][0] == {
        "gl_account": 400000,
        "amount": "100.00",  # exactly as typed: never through a binary float
        "cd_flag": "D",
        "tax_rate": 0.0,
    }


def message_after(html, anchor, message):
    """True when `message` is the error paragraph rendered right after the `anchor` markup."""
    pattern = re.escape(anchor) + r'[^>]*>\s*<p class="error" id="err-[^"]+" role="alert">'
    return re.search(pattern + re.escape(message) + "</p>", html) is not None


@pytest.mark.parametrize(
    "form,anchor,message",
    [
        (NEG_AMOUNT_FORM, 'id="amount_0"', "Amount must be greater than 0"),
        (NEG_AMOUNT_FORM, 'id="amount_1"', "Amount must be greater than 0"),
        (HUGE_AMOUNT_FORM, 'id="amount_0"', "Amount must be at most 10,000,000"),
        (TINY_AMOUNT_FORM, 'id="amount_0"', "Amount must be greater than 0"),
        (PRECISE_AMOUNT_FORM, 'id="amount_0"', "Amount can have at most 2 decimals"),
        (ONE_LINE_FORM, "<h2>Lines</h2", "An entry needs at least one debit and one credit line"),
        (UNBALANCED_FORM, "<h2>Lines</h2", "Debits and credits must balance"),
    ],
)
def test_shows_field_error_next_to_its_control(app_with_contract_stub, form, anchor, message):
    html = post_form(app_with_contract_stub, form).text
    assert "Traceback" not in html and "Risk score" not in html
    assert message_after(html, anchor, message), (anchor, message)


def test_unknown_error_code_falls_back_to_field_invalid():
    def handler(request):
        if request.url.path == "/health":
            return ready_health()
        body = {
            "errors": [{"code": "brand_new_code", "field": "user", "message": "Amount must be"}]
        }
        return httpx.Response(422, json=body)

    html = post_form(make_app(handler), VALID_FORM).text
    assert "Please check this field" in html
    assert "Amount must be" not in html


def test_message_text_from_api_is_never_used():
    def handler(request):
        if request.url.path == "/health":
            return ready_health()
        body = {
            "errors": [
                {
                    "code": "amount_not_positive",
                    "field": "lines.0.amount",
                    "message": "SERVER WORDING",
                }
            ]
        }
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
    assert len(ERROR_CODES) == 10
    assert ERROR_MESSAGES["amount_too_precise"] == "Amount can have at most 2 decimals"


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("nan", "Amount must be a number"),
        ("inf", "Amount must be a number"),
        ("-inf", "Amount must be a number"),
        # Sent as typed, "1e999" is an exact (huge) decimal for the API, not an infinity.
        ("1e999", "Amount must be at most 10,000,000"),
    ],
)
def test_non_finite_amount_is_reported_not_a_server_error(app_with_contract_stub, raw, message):
    form = make_form(("400000", raw, "D", "0"), ("200000", "100", "C", "0"))
    response = post_form(app_with_contract_stub, form)
    assert response.status_code == 200
    assert message in response.text


@pytest.mark.parametrize("raw", ["1.00000000000000001", "10000000.0000000001", "100.10"])
def test_amount_is_sent_exactly_as_typed(app_with_api_stub, raw):
    post_form(
        app_with_api_stub, make_form(("400000", f" {raw} ", "D", "0"), ("200000", raw, "C", "0"))
    )
    assert [line["amount"] for line in app_with_api_stub.posted[0]["lines"]] == [raw, raw]


def test_posting_id_conflict_is_explained_at_the_posting_id():
    def handler(request):
        if request.url.path == "/health":
            return ready_health()
        body = {"errors": [{"code": "posting_id_conflict", "field": "posting_id", "message": "x"}]}
        return httpx.Response(409, json=body)

    form = make_form(("400000", "100.00", "D", "0"), ("200000", "100.00", "C", "0"))
    form["posting_id"] = "JE-77"
    html = post_form(make_app(handler), form).text
    assert "The scoring service is unavailable" not in html and "Risk score" not in html
    assert message_after(html, 'id="posting_id"', POSTING_ID_CONFLICT_MESSAGE)
    assert 'value="JE-77"' in html and 'value="100.00"' in html  # the form keeps its values


def test_conflict_code_stays_outside_the_422_contract():
    assert POSTING_ID_CONFLICT_CODE == "posting_id_conflict"
    assert POSTING_ID_CONFLICT_CODE not in ERROR_CODES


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


def score_api(body, status=200):
    def handler(request):
        if request.url.path == "/health":
            return ready_health()
        return httpx.Response(status, json=body)

    return make_app(handler)


UNAVAILABLE = "The scoring service is unavailable, please retry"


@pytest.mark.parametrize(
    "body",
    [
        {"score": 0.5, "band": ["low"]},
        {"score": 0.5, "band": "medium"},
        {"score": 2, "band": "high"},
        {"score": 10**309, "band": "high"},
        {"score": -0.1, "band": "low"},
        {"score": "nan", "band": "low"},
        {"score": True, "band": "low"},
        {"score": None, "band": "low"},
        {"band": "low"},
        {"score": 0.5},
        [],
    ],
)
def test_malformed_success_response_shows_unavailable_banner(body):
    response = post_form(score_api(body), VALID_FORM)
    assert response.status_code == 200
    assert UNAVAILABLE in response.text
    assert 'id="result-title"' not in response.text
    assert not re.search(r"\d%", response.text.split("<main")[1].split("<form")[0])


def contribution(label="Entry amount", value=1500.5, amount=0.8, feature="amount_total"):
    return {
        "feature": feature,
        "label": label,
        "indicator": feature.startswith(("user_", "is_")),
        "value": value,
        "contribution": amount,
    }


def with_contributions(contributions, user_factors_withheld=False):
    body = {"posting_id": "JE-1", "score": 0.9, "band": "high", "model_version": "v1"}
    if contributions is not ...:
        body["contributions"] = contributions
    if isinstance(contributions, list):
        body["user_factors_withheld"] = user_factors_withheld
    return score_api(body)


def test_contributions_are_listed_in_words():
    items = [
        contribution(),
        contribution("Round amount (a multiple of 100)", 1, 0.5, "is_round_100"),
        contribution("Entered on a weekday", 0, 0.2, "is_weekend"),
    ]
    html = post_form(with_contributions(items), VALID_FORM).text
    assert "Selected upward factors" in html
    text = re.sub(r"<[^>]+>", "", html)  # the label and its value sit in separate spans
    assert "Entry amount: 1,500.5" in text
    assert "Round amount (a multiple of 100): yes" in text
    assert "Entered on a weekday" in html
    assert "Entered on a weekday: no" not in html
    assert (
        "These factors increased the model’s score relative to its baseline. Other factors can offset them."
        in html
    )
    assert "Factors specific to the entry's user are not shown." not in html


def test_empty_contributions_say_nothing_raised_the_score():
    html = post_form(with_contributions([]), VALID_FORM).text
    assert "Selected upward factors" in html and "No upward factors available to display." in html
    assert "Model explanation (SHAP)" not in html


@pytest.mark.parametrize("contributions", [None, ...], ids=["null", "absent"])
def test_no_contributions_shows_nothing_about_explanations(contributions):
    html = post_form(with_contributions(contributions), VALID_FORM).text
    assert "Risk score" in html
    assert "Selected upward factors" not in html and "SHAP" not in html
    assert ("scaled ranking score" in html) == (contributions is None)


def test_training_user_factor_is_rejected_by_frontend():
    items = [contribution("Entered by user <script>x</script>\n", 1, 0.3, "user_<script>")]
    response = post_form(with_contributions(items), VALID_FORM)
    assert UNAVAILABLE in response.text
    assert 'id="result-title"' not in response.text


def test_contribution_labels_are_autoescaped():
    html = post_form(
        with_contributions([contribution("Entry <script>alert(1)</script>")]), VALID_FORM
    ).text
    text = re.sub(r"<[^>]+>", "", html)  # the label and its value sit in separate spans
    assert "Entry &lt;script&gt;alert(1)&lt;/script&gt;: 1,500.5" in text
    assert "Entry <script>alert(1)</script>" not in html


def test_withheld_user_factor_is_disclosed_without_an_identity():
    html = post_form(with_contributions([contribution()], True), VALID_FORM).text
    assert "Factors specific to the entry's user are not shown." in html


@pytest.mark.parametrize(
    "user_factors_withheld",
    ["true", None, 1],
    ids=["string", "null", "integer"],
)
def test_non_boolean_user_factors_withheld_shows_unavailable_banner(user_factors_withheld):
    response = post_form(with_contributions([contribution()], user_factors_withheld), VALID_FORM)
    assert response.status_code == 200
    assert UNAVAILABLE in response.text
    assert 'id="result-title"' not in response.text


@pytest.mark.parametrize(
    "contributions",
    [
        [contribution()] * 4,
        [contribution(amount=-0.1)],
        [contribution(amount=0)],
        [contribution(value=True)],
        [contribution(amount=True)],
        [contribution(amount="0.5")],
        [contribution(value=10**309)],
        [{"feature": "amount_total", "value": 1.0, "contribution": 0.5}],
        [contribution(label="")],
        [contribution(label=7)],
        ["junk"],
        {"label": "x"},
        "junk",
    ],
)
def test_malformed_contributions_show_unavailable_banner(contributions):
    response = post_form(with_contributions(contributions), VALID_FORM)
    assert response.status_code == 200
    assert UNAVAILABLE in response.text
    assert 'id="result-title"' not in response.text


def test_310_digit_account_is_sent_to_the_api_not_a_server_error(app_with_contract_stub):
    seen = []

    def handler(request):
        if request.url.path == "/health":
            return ready_health()
        seen.append(json.loads(request.content))
        body = {
            "errors": [{"code": "field_invalid", "field": "lines.0.gl_account", "message": "x"}]
        }
        return httpx.Response(422, json=body)

    form = make_form(("9" * 310, "100", "D", "0"), ("200000", "100", "C", "0"))
    response = post_form(make_app(handler), form)
    assert response.status_code == 200
    assert seen[0]["lines"][0]["gl_account"] == int("9" * 310)
    assert message_after(response.text, 'id="gl_account_0"', "Please check this field")


@pytest.mark.parametrize(
    "health",
    [
        httpx.Response(500, json={"status": "ready"}),
        httpx.Response(503, json={"status": "not_ready"}),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"status": "booting"}),
        httpx.Response(200, json=["ready"]),
        httpx.Response(200, text="not json"),
    ],
)
def test_bad_health_is_unavailable_not_warming(health):
    app = make_app(lambda request: health)
    html = client(app).get("/").text
    assert UNAVAILABLE in html
    assert "Model warming up" not in html and "disabled" not in html


def test_audited_period_matches_the_serving_rule():
    from jerisk.data.schema import FISCAL_YEARS

    assert AUDITED_PERIOD == (f"{min(FISCAL_YEARS)}-01-01", f"{max(FISCAL_YEARS)}-12-31")


def test_posting_date_input_is_bounded_to_the_audited_period(app_with_api_stub):
    html = app_with_api_stub.test_client().get("/").get_data(as_text=True)
    assert 'min="2023-01-01" max="2024-12-31"' in html
    assert "Audited period: 2023&ndash;2024" in html


# --- Build a sample (Task 13) -------------------------------------------------------------

PAPER = {
    "id": 3,
    "created_at": "2026-12-04T10:00:00Z",
    "period_start": "2024-01-01",
    "period_end": "2024-03-31",
    "k": 2,
    "population": 180,
    "model_version": "7",
    "run_id": "abc123",
    "data_hash": "f" * 64,
    "selected": [
        {
            "rank": 1,
            "posting_id": "JE-9",
            "score": 0.8123,
            "reasons": [
                {"code": "weekend", "text": "Entered on a weekend"},
                {"code": "round_amount", "text": "Round amount (a multiple of 100)"},
            ],
        },
        {"rank": 2, "posting_id": "JE-4", "score": 0.5, "reasons": []},
    ],
}
SAMPLE_FORM = {"period_start": "2024-01-01", "period_end": "2024-03-31", "k": "2"}


def sample_api(status=200, body=PAPER, seen=None):
    def handler(request):
        if request.url.path == "/health":
            return ready_health()
        if request.url.path == "/sample/3.md":
            return httpx.Response(
                200, text="# Working paper 3\n", headers={"content-type": "text/markdown"}
            )
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(status, json=body)

    return make_app(handler)


def test_sample_form_shows_the_default_k():
    html = client(sample_api()).get("/sample").text
    for name in ("period_start", "period_end", "k"):
        assert f'name="{name}"' in html
    assert "1% of the period" in html


def test_sample_result_lists_entries_scores_and_reasons():
    seen = []
    html = client(sample_api(seen=seen)).post("/sample", data=SAMPLE_FORM).text
    assert seen == [{"period_start": "2024-01-01", "period_end": "2024-03-31", "k": "2"}]
    assert "JE-9" in html and "JE-4" in html
    assert "81.2%" in html and "50.0%" in html
    assert "Entered on a weekend" in html and "Round amount (a multiple of 100)" in html
    assert "f" * 64 in html and "abc123" in html and ">7<" in html
    assert 'href="/sample/3.md"' in html


def test_empty_k_is_not_sent():
    seen = []
    client(sample_api(seen=seen)).post("/sample", data={**SAMPLE_FORM, "k": " "})
    assert seen == [{"period_start": "2024-01-01", "period_end": "2024-03-31"}]


def test_sample_markdown_is_downloaded_through_the_frontend():
    r = client(sample_api()).get("/sample/3.md")
    assert r.status_code == 200 and r.text == "# Working paper 3\n"
    assert r.headers["content-type"].startswith("text/markdown")
    assert 'attachment; filename="working-paper-3.md"' == r.headers["content-disposition"]


def test_sample_empty_period_is_explained():
    body = {"errors": [{"code": "period_empty", "field": "period", "message": "x"}]}
    html = client(sample_api(422, body)).post("/sample", data=SAMPLE_FORM).text
    assert ERROR_MESSAGES["period_empty"] in html


def test_sample_field_error_next_to_its_control():
    body = {"errors": [{"code": "field_invalid", "field": "k", "message": "x"}]}
    html = client(sample_api(422, body)).post("/sample", data=SAMPLE_FORM).text
    assert 'id="err-k-1"' in html and "Please check this field" in html


def test_sample_503_shows_warming_up():
    html = (
        client(sample_api(503, {"detail": "model not ready"}))
        .post("/sample", data=SAMPLE_FORM)
        .text
    )
    assert "warming up" in html


@pytest.mark.parametrize(
    "body",
    [
        [],
        {**PAPER, "selected": "x"},
        {**PAPER, "selected": [{**PAPER["selected"][0], "score": 2}]},
        {**PAPER, "selected": [{**PAPER["selected"][0], "reasons": [{"code": "weekend"}]}]},
        {k: v for k, v in PAPER.items() if k != "data_hash"},
        {**PAPER, "id": "3"},
    ],
)
def test_malformed_paper_shows_unavailable(body):
    html = client(sample_api(200, body)).post("/sample", data=SAMPLE_FORM).text
    assert "unavailable" in html and "Selected entries" not in html


def test_sample_markdown_unknown_paper_is_404():
    def handler(request):
        return httpx.Response(404, json={"detail": "working paper not found"})

    assert client(make_app(handler)).get("/sample/8.md").status_code == 404


def test_tampered_paper_download_explains_the_integrity_failure():
    def handler(request):
        body = {"code": "paper_integrity_failed", "detail": "x"}
        return httpx.Response(500, json=body)

    r = client(make_app(handler)).get("/sample/3.md")
    assert r.status_code == 500
    assert PAPER_INTEGRITY_MESSAGE in r.text
    assert "attachment" not in r.headers.get("content-disposition", "")


def test_other_download_failure_is_not_called_an_integrity_failure():
    def handler(request):
        return httpx.Response(500, json={"detail": "boom"})

    r = client(make_app(handler)).get("/sample/3.md")
    assert r.status_code == 502 and PAPER_INTEGRITY_MESSAGE not in r.text


def test_sampling_unavailable_is_not_called_a_warm_up():
    body = {"code": "sampling_unavailable", "detail": "model not ready for sampling"}
    html = client(sample_api(503, body)).post("/sample", data=SAMPLE_FORM).text
    assert "warming up" not in html
    assert SAMPLING_UNAVAILABLE_MESSAGE in html


def test_sample_503_with_model_not_ready_code_is_a_warm_up():
    body = {"code": "model_not_ready", "detail": "model not ready"}
    html = client(sample_api(503, body)).post("/sample", data=SAMPLE_FORM).text
    assert "warming up" in html


def test_sample_table_shows_control_characters_visibly():
    paper = {
        **PAPER,
        "selected": [
            {"rank": 1, "posting_id": "JE A", "score": 0.5, "reasons": []},
            {"rank": 2, "posting_id": "JE\nA", "score": 0.4, "reasons": []},
        ],
    }
    html = client(sample_api(200, paper)).post("/sample", data=SAMPLE_FORM).text
    assert "<td>JE A</td>" in html and "<td>JE\\nA</td>" in html
    assert "JE\nA" not in html  # no raw newline inside a cell


def test_visible_text_filter_keeps_autoescape():
    paper = {
        **PAPER,
        "selected": [{"rank": 1, "posting_id": "<b>x</b>", "score": 0.5, "reasons": []}],
    }
    html = client(sample_api(200, paper)).post("/sample", data=SAMPLE_FORM).text
    assert "&lt;b&gt;x&lt;/b&gt;" in html and "<b>x</b>" not in html


@pytest.mark.parametrize("decision", ["accept", "overrule"])
def test_feedback_form_uses_returned_id_and_posts_reason(decision):
    submissions = []

    def handler(r):
        if r.url.path == "/health":
            return ready_health()
        if r.url.path == "/score":
            return httpx.Response(
                200,
                json={
                    "posting_id": "api-generated",
                    "score": 0.4,
                    "band": "review",
                    "model_version": "1",
                },
            )
        submissions.append(r)
        assert r.url.path == "/feedback"
        assert json.loads(r.content) == {
            "posting_id": "api-generated",
            "decision": decision,
            "reason": "Checked invoice",
        }
        return httpx.Response(201)

    browser = make_app(handler).test_client()
    html = browser.post("/", data={**VALID_FORM, "posting_id": ""}).get_data(as_text=True)
    assert 'action="/feedback"' in html and 'value="api-generated"' in html
    assert 'value="accept"' in html and 'value="overrule"' in html
    assert re.search(r'<textarea[^>]*name="reason"[^>]*required', html)
    page = browser.post(
        "/feedback",
        data={"posting_id": "api-generated", "decision": decision, "reason": "Checked invoice"},
    )
    assert page.status_code == 303
    for _ in range(2):
        receipt = browser.get(page.location)
        assert "Feedback recorded" in receipt.text
        assert 'href="/"' in receipt.text
    assert len(submissions) == 1


@pytest.mark.parametrize(
    ("status", "code", "field", "expected"),
    [
        (404, "posting_id_unknown", "posting_id", "No scored entry"),
        (422, "field_invalid", "reason", "Please check this field"),
    ],
)
def test_feedback_form_displays_contract_error(status, code, field, expected):
    response = httpx.Response(
        status, json={"errors": [{"code": code, "field": field, "message": "internal text"}]}
    )
    page = (
        make_app(lambda r: response)
        .test_client()
        .post(
            "/feedback",
            data={"posting_id": "A", "decision": "overrule", "reason": "reason to retain"},
        )
    )
    html = page.get_data(as_text=True)
    assert expected in html and "internal text" not in html
    assert "reason to retain" in html


def test_feedback_reason_maxlength():
    page = (
        make_app(lambda r: httpx.Response(422, json={"errors": []}))
        .test_client()
        .post("/feedback", data={"reason": "Retained"})
    )
    assert re.search(r'<textarea[^>]*maxlength="1000"', page.text)


def test_factor_values_preserve_units_and_numeric_one():
    from app import shown_value

    assert shown_value("amount_pct_in_account", 0.975) == "97.5%"
    assert shown_value("posting_hour", 2) == "02:00"
    assert shown_value("n_lines", 1) == "1"


def _header_field_invalid_handler(field):
    def handler(request):
        if request.url.path == "/health":
            return ready_health()
        body = {"errors": [{"code": "field_invalid", "field": field, "message": "x"}]}
        return httpx.Response(422, json=body)

    return handler


def test_empty_posting_date_says_the_field_is_required():
    form = make_form(("400000", "100", "D", "0"), ("200000", "100", "C", "0"), posting_date="")
    response = post_form(make_app(_header_field_invalid_handler("posting_date")), form)
    assert '<p class="error" id="err-posting_date-1" role="alert">This field is required</p>' in (
        response.text
    )
    assert "Please check this field" not in response.text


def test_filled_but_invalid_posting_date_keeps_the_generic_message():
    form = make_form(("400000", "100", "D", "0"), ("200000", "100", "C", "0"))
    response = post_form(make_app(_header_field_invalid_handler("posting_date")), form)
    assert '<p class="error" id="err-posting_date-1" role="alert">Please check this field</p>' in (
        response.text
    )
    assert "This field is required" not in response.text
