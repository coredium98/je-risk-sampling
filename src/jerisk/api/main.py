"""The Model API: scores journal entries with the ``production`` version of ``je-risk``.

Endpoints:

- ``POST /score``: validates one entry (``schemas.JournalEntryIn``, then the Task 1b serving
  rules), scores it, stores the raw entry and the prediction, and answers
  ``{"posting_id", "score", "band", "model_version"}``. Validation failures answer 422 with the
  contract body ``{"errors": [{"code", "field", "message"}]}``; no served model answers 503.
- ``GET /health``: ``{"status": "ready" | "not_ready", "model_version"}``.
- ``GET /metrics``: Prometheus metrics ``api_requests_total{endpoint,status}``,
  ``api_request_latency_seconds{endpoint}``, ``api_errors_total`` (responses with status 500 or
  more, unhandled exceptions included) and ``api_model_refresh_failures_total``.

Re-scoring a stored ``posting_id`` with the identical entry adds a prediction; a different
entry under it answers 409 ``{"errors": [{"code": "posting_id_conflict", "field":
"posting_id", "message"}]}`` and writes nothing (see ``db.store_scoring``).

Limit: ``/score`` has no authentication. This is a course demo on a private Compose network;
any client that reaches the port can score and store entries.

Run with ``uvicorn jerisk.api.main:create_app --factory``. Configuration comes from the
environment: ``JERISK_DATABASE_URL`` (required), ``MODEL_REFRESH_SECONDS`` (default 60) and the
usual ``MLFLOW_TRACKING_URI``.
"""

import os
import time
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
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
    EntryRejected,
    HealthOut,
    JournalEntryIn,
    ScoreOut,
    band_for,
    error,
    ledger_error,
    parse_entry,
)
from jerisk.data.schema import TRAINING_COLUMNS, DataValidationError, validate_ledger

DEFAULT_REFRESH_SECONDS = 60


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


def ledger_lines(header: dict, lines: list[dict]) -> pd.DataFrame:
    """One row per line with exactly ``TRAINING_COLUMNS``, typed as the ledger loader types them."""
    df = pd.DataFrame([{**header, **line} for line in lines])
    for column in ("posting_date", "document_date", "entered_date"):
        df[column] = pd.to_datetime(df[column], format="ISO8601")
    return df[list(TRAINING_COLUMNS)]


def _route_path(request: Request) -> str:
    route = request.scope.get("route")
    return getattr(route, "path", "other")


def create_app(
    database_url: str | None = None,
    refresh_seconds: int | None = None,
    holder: ModelHolder | None = None,
) -> FastAPI:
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
    latency = Histogram(
        "api_request_latency_seconds", "Request latency.", ["endpoint"], registry=registry
    )
    errors_total = Counter("api_errors", "Responses with status >= 500.", registry=registry)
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

    @app.exception_handler(db.PostingIdConflict)
    async def on_posting_id_conflict(request: Request, exc: db.PostingIdConflict):
        # A 409, outside the frontend's 422 contract: posting_id_conflict is not in ERROR_CODES.
        conflict = error("posting_id_conflict", "posting_id", str(exc))
        return JSONResponse(status_code=409, content={"errors": [conflict]})

    def score_entry(entry: JournalEntryIn) -> ScoreOut | None:
        posting_id = entry.posting_id or f"api-{uuid.uuid4()}"
        header, lines = entry_record(entry, posting_id)
        frame = ledger_lines(header, lines)
        try:
            validate_ledger(frame, mode="serving")
        except DataValidationError as exc:
            raise EntryRejected([ledger_error(exc.code, str(exc), exc.column)]) from None
        served = holder.current()
        if served is None:
            return None
        start = time.perf_counter()
        out = served.model.predict(frame)
        latency_ms = (time.perf_counter() - start) * 1000
        score = float(out.loc[out["posting_id"] == posting_id, "score"].iloc[0])
        db.store_scoring(engine, posting_id, header, lines, served.version, score, latency_ms)
        return ScoreOut(
            posting_id=posting_id,
            score=score,
            band=band_for(score),
            model_version=served.version,
        )

    @app.exception_handler(EntryRejected)
    async def on_entry_rejected(request: Request, exc: EntryRejected):
        return JSONResponse(status_code=422, content={"errors": exc.errors})

    def parse_and_score(raw: bytes) -> ScoreOut | None:
        return score_entry(parse_entry(raw))

    # The body is read raw and validated by ``parse_entry`` (exact decimals, contract errors for
    # undecodable bodies) rather than by FastAPI's float-based JSON parsing.
    @app.post(
        "/score",
        response_model=ScoreOut,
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
    async def score(request: Request):
        result = await run_in_threadpool(parse_and_score, await request.body())
        if result is None:
            return JSONResponse(status_code=503, content={"detail": "model not ready"})
        return result

    @app.get("/health", response_model=HealthOut)
    async def health():
        version = holder.version
        return HealthOut(status="ready" if version else "not_ready", model_version=version)

    @app.get("/metrics")
    async def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app
