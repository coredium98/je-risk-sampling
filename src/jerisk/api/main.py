"""The Model API: scores journal entries with the ``production`` version of ``je-risk``.

Endpoints:

- ``POST /score``: validates one entry (``schemas.JournalEntryIn``, then the Task 1b serving
  rules), scores it, stores the raw entry and the prediction, and answers
  ``{"posting_id", "score", "band", "model_version", "contributions"}``. ``contributions`` holds
  up to 3 positive TreeSHAP contributions (log-odds, ``{"feature", "label", "indicator", "value",
  "contribution"}``) when requested with ``?explain=true``. No eligible upward factors gives
  ``[]``. Isolation Forest gives ``null``; ordinary requests omit the field. Validation failures
  answer 422 with the contract body ``{"errors": [{"code", "field", "message"}]}``; no
  served model answers 503 ``{"code": "model_not_ready", "detail": "model not ready"}``.
- ``POST /feedback``: append an accept/overrule decision and reason for a scored posting ID.
  Answers 201 after commit, 404 for an unknown posting ID or 422 for invalid input.
- ``POST /sample``: Build-a-sample mode (``jerisk.sampling.working_paper``). The body
  ``{"period_start", "period_end", "k"}`` (``schemas.SampleIn``) is validated like ``/score``'s
  (422 contract); the period's stored entries are re-scored under the current version, the K
  riskiest are selected with their reasons, and the stored working paper is answered. No entry
  in the period answers 422 ``period_empty`` and stores nothing; no served model answers 503
  ``{"code": "model_not_ready", "detail"}``, a model without reference statistics 503
  ``{"code": "sampling_unavailable", "detail"}``.
- ``GET /sample/{id}``: the stored paper, regenerated from its snapshot (no model needed). A
  paper that fails its integrity check answers 500 ``{"code": "paper_integrity_failed",
  "detail"}`` and is logged.
- ``GET /sample/{id}.md``: the same paper as a Markdown download.
- ``GET /health``: ``{"status": "ready" | "not_ready", "model_version"}``.
- ``GET /metrics``: Prometheus metrics ``api_requests_total{endpoint,status}``,
  ``api_request_latency_seconds{endpoint}``, ``api_errors_total`` (responses with status 500 or
  more, unhandled exceptions included), ``api_model_refresh_failures_total`` and
  ``api_feedback_total{decision}``.

Re-scoring a stored ``posting_id`` with the identical entry adds a prediction; a different
entry under it answers 409 ``{"errors": [{"code": "posting_id_conflict", "field":
"posting_id", "message"}]}`` and writes nothing (see ``db.store_scoring``).

Limit: ``/score`` has no authentication. This is a course demo on a private Compose network;
any client that reaches the port can score and store entries.

Run with ``uvicorn jerisk.api.main:create_app --factory``. Configuration comes from the
environment: ``JERISK_DATABASE_URL`` (required), ``MODEL_REFRESH_SECONDS`` (default 60) and the
usual ``MLFLOW_TRACKING_URI``.
"""

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from starlette.concurrency import run_in_threadpool

from jerisk.api import db
from jerisk.api.model_holder import ModelHolder
from jerisk.api.schemas import (
    ContributionOut,
    EntryRejected,
    FeedbackIn,
    HealthOut,
    JournalEntryIn,
    SampleIn,
    ScoreOut,
    band_for,
    error,
    ledger_error,
    parse_entry,
    parse_feedback,
    parse_sample,
)
from jerisk.data.schema import DataValidationError, validate_ledger
from jerisk.sampling import working_paper

DEFAULT_REFRESH_SECONDS = 60
SCORE_PATH = "/score"

logger = logging.getLogger(__name__)

# A stored working paper that fails its integrity check (``working_paper.SnapshotMismatch``):
# answered 500, not 409, because the client can do nothing to resolve it; the stored record no
# longer agrees with its own hash and must be investigated. The code is what clients key on.
PAPER_INTEGRITY_CODE = "paper_integrity_failed"

# 503 bodies carry a stable code next to their detail: no served model yet (``model_not_ready``,
# /score and /sample), or a served model without reference statistics (``sampling_unavailable``,
# /sample only: a model is served, so it is not a warm-up).
NOT_READY = {"code": "model_not_ready", "detail": "model not ready"}
SAMPLING_UNAVAILABLE = {"code": "sampling_unavailable", "detail": "model not ready for sampling"}
PAPER_INTEGRITY_DETAIL = "working paper integrity check failed"


# The error envelope of ``/score`` (422 contract and 409 conflict), declared for the API docs.
_ERRORS_CONTENT = {
    "application/json": {
        "schema": {
            "type": "object",
            "required": ["errors"],
            "properties": {
                "errors": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["code", "field", "message"],
                        "properties": {
                            "code": {"type": "string"},
                            "field": {"type": "string"},
                            "message": {"type": "string"},
                        },
                    },
                }
            },
        }
    }
}


def _inline_schema(model) -> dict:
    """JSON schema of ``model`` with its ``$defs`` inlined, for the OpenAPI request body.

    ``/score`` reads its body raw (exact decimals), so FastAPI cannot derive the request schema;
    it is declared here so the API docs still show it.
    """
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            ref = node.get("$ref", "")
            if ref.startswith("#/$defs/"):
                return resolve(defs[ref.removeprefix("#/$defs/")])
            return {key: resolve(value) for key, value in node.items()}
        if isinstance(node, list):
            return [resolve(item) for item in node]
        return node

    return resolve(schema)


def entry_record(entry: JournalEntryIn, posting_id: str) -> tuple[dict, list[dict]]:
    """The entry as stored: JSON header and lines, together exactly ``TRAINING_COLUMNS``."""
    header = {
        "posting_id": posting_id,
        "posting_date": entry.posting_date.isoformat(),
        "document_date": entry.document_date.isoformat(),
        "entered_date": entry.entered_date.isoformat(),
        "user": entry.user,
        "text": entry.text,
    }
    lines = [
        {
            "gl_account": line.gl_account,
            "amount": float(line.amount),
            "cd_flag": line.cd_flag,
            "tax_rate": line.tax_rate + 0.0,  # -0.0 is stored as 0.0, as Postgres jsonb does
        }
        for line in entry.lines
    ]
    return header, lines


def _route_path(request: Request) -> str:
    route = request.scope.get("route")
    return getattr(route, "path", "other")


def _configure_logging() -> None:
    """Send the ``jerisk`` loggers to stderr at INFO, so container logs show model swaps,
    refusals and integrity failures; left alone when the host already configured logging."""
    package = logging.getLogger("jerisk")
    if package.handlers or logging.getLogger().handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    package.addHandler(handler)
    package.setLevel(logging.INFO)


def create_app(
    database_url: str | None = None,
    refresh_seconds: int | None = None,
    holder: ModelHolder | None = None,
) -> FastAPI:
    _configure_logging()
    database_url = database_url or os.environ.get("JERISK_DATABASE_URL")
    if not database_url:
        raise RuntimeError("JERISK_DATABASE_URL is not set")
    if refresh_seconds is None:
        refresh_seconds = int(os.environ.get("MODEL_REFRESH_SECONDS", DEFAULT_REFRESH_SECONDS))

    registry = CollectorRegistry()
    requests_total = Counter(
        "api_requests",
        "Requests by endpoint and status.",
        ["endpoint", "status"],
        registry=registry,
    )
    feedback_total = Counter(
        "api_feedback", "Committed feedback decisions.", ["decision"], registry=registry
    )
    for decision in ("accept", "overrule"):
        feedback_total.labels(decision=decision)
    latency = Histogram(
        "api_request_latency_seconds", "Request latency.", ["endpoint"], registry=registry
    )
    errors_total = Counter("api_errors", "Responses with status >= 500.", registry=registry)
    # /score outcomes for the "API degraded" alert: error = a 5xx response, success = any other
    # response. Both children, and the /score latency child, are created here at 0, before any
    # traffic: Prometheus then sees a first burst of errors as an increase from 0, and an idle
    # API exports its /score series (missing series mean missing telemetry, not idleness).
    score_outcomes = Counter(
        "api_score_outcomes",
        "/score responses by outcome: error (status >= 500) or success.",
        ["outcome"],
        registry=registry,
    )
    for outcome in ("success", "error"):
        score_outcomes.labels(outcome=outcome)
    latency.labels(endpoint=SCORE_PATH)
    holder = holder or ModelHolder(refresh_seconds, registry=registry)
    engine = db.create_engine(database_url)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        holder.start()
        try:
            yield
        finally:
            holder.stop()
            engine.dispose()

    app = FastAPI(title="je-risk model API", lifespan=lifespan)

    @app.middleware("http")
    async def observe(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            endpoint = _route_path(request)
            requests_total.labels(endpoint=endpoint, status=str(status)).inc()
            latency.labels(endpoint=endpoint).observe(time.perf_counter() - start)
            if status >= 500:
                errors_total.inc()
            if endpoint == SCORE_PATH:
                score_outcomes.labels(outcome="error" if status >= 500 else "success").inc()

    @app.exception_handler(db.PostingIdConflict)
    async def on_posting_id_conflict(request: Request, exc: db.PostingIdConflict):
        # A 409, outside the frontend's 422 contract: posting_id_conflict is not in ERROR_CODES.
        conflict = error("posting_id_conflict", "posting_id", str(exc))
        return JSONResponse(status_code=409, content={"errors": [conflict]})

    def score_entry(entry: JournalEntryIn, explain: bool) -> ScoreOut | None:
        posting_id = entry.posting_id or f"api-{uuid.uuid4()}"
        header, lines = entry_record(entry, posting_id)
        frame = db.ledger_lines(header, lines)
        try:
            validate_ledger(frame, mode="serving")
        except DataValidationError as exc:
            raise EntryRejected([ledger_error(exc.code, str(exc), exc.column)]) from None
        served = holder.current()
        if served is None:
            return None
        start = time.perf_counter()
        contributions = None
        if explain:
            model = served.model.unwrap_python_model()
            out, features = model.score_with_features(frame)
        else:
            out = served.model.predict(frame)
        latency_ms = (time.perf_counter() - start) * 1000
        if explain:
            explanation = model.explain_features(features)[posting_id]
            if explanation.factors is not None:
                contributions = [ContributionOut(**item) for item in explanation.factors]
        score = float(out.loc[out["posting_id"] == posting_id, "score"].iloc[0])
        result_fields = {
            "posting_id": posting_id,
            "score": score,
            "band": band_for(score),
            "model_version": served.version,
        }
        if explain:
            result_fields["contributions"] = contributions
            if explanation.factors is not None:
                result_fields["user_factors_withheld"] = explanation.user_factors_withheld
        result = ScoreOut(**result_fields)
        db.store_scoring(engine, posting_id, header, lines, served.version, score, latency_ms)
        return result

    @app.exception_handler(EntryRejected)
    async def on_entry_rejected(request: Request, exc: EntryRejected):
        return JSONResponse(status_code=422, content={"errors": exc.errors})

    def parse_and_score(raw: bytes, explain: bool) -> ScoreOut | None:
        return score_entry(parse_entry(raw), explain)

    # The body is read raw and validated by ``parse_entry`` (exact decimals, contract errors for
    # undecodable bodies) rather than by FastAPI's float-based JSON parsing.
    @app.post(
        SCORE_PATH,
        response_model=ScoreOut,
        response_model_exclude_unset=True,
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {"application/json": {"schema": _inline_schema(JournalEntryIn)}},
            }
        },
        responses={
            409: {"description": "posting_id_conflict", "content": _ERRORS_CONTENT},
            422: {"description": "Invalid entry", "content": _ERRORS_CONTENT},
            503: {"description": "Model not ready"},
        },
    )
    async def score(request: Request, explain: str = "false"):
        if explain not in {"true", "false"}:
            raise EntryRejected([error("field_invalid", "explain", "Use true or false.")])
        result = await run_in_threadpool(parse_and_score, await request.body(), explain == "true")
        if result is None:
            return JSONResponse(status_code=503, content=NOT_READY)
        return result

    @app.post(
        "/feedback",
        status_code=201,
        response_class=Response,
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {"application/json": {"schema": _inline_schema(FeedbackIn)}},
            }
        },
        responses={
            404: {"description": "Unknown posting ID", "content": _ERRORS_CONTENT},
            422: {"description": "Invalid feedback", "content": _ERRORS_CONTENT},
        },
    )
    async def feedback(request: Request):
        decision = parse_feedback(await request.body())
        stored = await run_in_threadpool(
            db.store_feedback, engine, decision.posting_id, decision.decision, decision.reason
        )
        if not stored:
            return JSONResponse(
                status_code=404,
                content={
                    "errors": [
                        error(
                            "posting_id_unknown",
                            "posting_id",
                            "No scored entry has this posting ID.",
                        )
                    ]
                },
            )
        feedback_total.labels(decision=decision.decision).inc()
        return Response(status_code=201)

    def sample_paper(raw: bytes) -> tuple[int, dict]:
        """``(status, body)``: 200 and the paper, or 503 when no served model can build one."""
        request = parse_sample(raw)
        try:
            paper = working_paper.build_sample(
                request.period_start, request.period_end, request.k, engine, holder
            )
        except working_paper.ModelNotReadyForSampling:
            return 503, SAMPLING_UNAVAILABLE
        except working_paper.ModelNotReady:
            return 503, NOT_READY
        except working_paper.EmptyPopulation as exc:
            raise EntryRejected([error("period_empty", "period", str(exc))]) from None
        return 200, paper.to_dict()

    # Raw body, like /score: dates and K are checked literally (no float or Unix-time parsing).
    @app.post(
        "/sample",
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {"application/json": {"schema": _inline_schema(SampleIn)}},
            }
        },
        responses={
            422: {"description": "Invalid request or empty period", "content": _ERRORS_CONTENT},
            503: {"description": "Model not ready, or not ready for sampling"},
        },
    )
    async def sample(request: Request):
        status, result = await run_in_threadpool(sample_paper, await request.body())
        if status != 200:
            return JSONResponse(status_code=status, content=result)
        return result

    @app.exception_handler(working_paper.SnapshotMismatch)
    async def on_snapshot_mismatch(request: Request, exc: working_paper.SnapshotMismatch):
        logger.error("working paper integrity check failed: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"code": PAPER_INTEGRITY_CODE, "detail": PAPER_INTEGRITY_DETAIL},
        )

    def stored_paper(paper_id: str) -> working_paper.WorkingPaper | None:
        if not paper_id.isascii() or not paper_id.isdigit():
            return None
        try:
            return working_paper.regenerate(int(paper_id), engine)
        except working_paper.PaperNotFound:
            return None

    # Declared before /sample/{paper_id}, which would otherwise also match "1.md".
    @app.get("/sample/{paper_id}.md", response_class=PlainTextResponse)
    async def sample_markdown(paper_id: str):
        paper = await run_in_threadpool(stored_paper, paper_id)
        if paper is None:
            return JSONResponse(status_code=404, content={"detail": "working paper not found"})
        return PlainTextResponse(
            paper.to_markdown(),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="working-paper-{paper.id}.md"'},
        )

    @app.get("/sample/{paper_id}")
    async def sample_json(paper_id: str):
        paper = await run_in_threadpool(stored_paper, paper_id)
        if paper is None:
            return JSONResponse(status_code=404, content={"detail": "working paper not found"})
        return paper.to_dict()

    @app.get("/health", response_model=HealthOut)
    async def health():
        version = holder.version
        return HealthOut(status="ready" if version else "not_ready", model_version=version)

    @app.get("/metrics")
    async def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app
