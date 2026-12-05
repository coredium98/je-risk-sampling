"""The monitoring flow (jerisk side): close windows, prepare them for Evidently, write metrics.

``monitoring_flow`` runs every 2 minutes (``jerisk.flows_runner``). Each run:

1. lists the closed windows after the last data pass (``tumbling_windows``) and, for each one,
   picks the version that scored most of its entries (ties: the latest version), loads that
   version's model and reference bundle, and writes in one transaction: the version's reference
   table and calibration windows (once per version), its first-digit threshold row
   (``monitoring_thresholds``, metric ``digit_mad``, ``alerts`` false; once per version), the
   data pass, the window's entries with their score and their features as that model sees
   them, and the ``data`` metrics (``n_entries``, ``digit_mad`` judged against that stored
   threshold, not the bundle's ``mad_threshold``, which stays the registry's record);
2. for each data pass whose labels are mature and that has no performance pass yet, joins the
   entries of that data pass with the labels released by then and writes, in one transaction,
   the performance pass, the released labels and the ``performance`` metrics
   (``labelled_entries``, ``label_coverage``, ``topk_hit_rate``).

Every pass is written once: the pass row is inserted first with ``ON CONFLICT DO NOTHING`` and
the rest of its transaction is skipped when it already existed. A pass that is not ready writes
nothing. The performance pass measures the entries of its data pass. A window holds the latest
prediction per ``posting_id`` within the window, so it never changes once prepared; an entry
re-scored later also appears in the later window. Below ``MIN_ENTRIES`` entries no model or
bundle is loaded: the window is ``insufficient_data`` and keeps its entry ids and scores.

The ``monitoring`` container (Evidently) reads the passes and writes the ``drift`` and
``classification`` metrics; see ``monitoring/app.py``.

Model code: like the API (``jerisk.api.model_holder``), this process has already imported
``jerisk``, so a loaded version runs this process's feature code; a version whose run's
``code_digest`` tag differs from the running code is refused.
"""

import contextvars
import http.client
import logging
import os
import resource
import socket
import ssl
import tempfile
import urllib.error
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx
import mlflow
import numpy as np
import pandas as pd
import requests
import sqlalchemy as sa
import urllib3
from google.protobuf.json_format import ParseError
from mlflow.exceptions import MlflowException, RestException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST, ErrorCode
from mlflow.store.artifact.artifact_repository_registry import get_artifact_repository
from mlflow.utils import rest_utils
from prefect import flow
from prefect.deployments import run_deployment
from prefect.exceptions import ObjectNotFound
from sqlalchemy.engine import Engine

from jerisk.data.download import DownloadHTTPError, fetch_dib, load_ledger
from jerisk.data.schema import TRAINING_COLUMNS
from jerisk.data.split import entry_ids_hash, holdout_split, split_by_year
from jerisk.deployment_names import TRAINING_DEPLOYMENT
from jerisk.features.build import indicator_columns
from jerisk.features.digits import (
    CALIBRATION_N_WINDOWS,
    CALIBRATION_Q,
    CALIBRATION_SEED,
    CALIBRATION_WINDOW,
    calibrate_mad_threshold,
    calibration_windows,
    clean_entry_amounts,
)
from jerisk.monitoring import tables as t
from jerisk.monitoring.metrics import (
    DEFAULT_LABEL_DELAY_SEC,
    MIN_ENTRIES,
    WINDOW_MINUTES,
    Window,
    WindowData,
    as_json_records,
    compute_data_metrics,
    compute_performance_metrics,
    feature_kinds,
    load_window,
    performance_ready,
    scoring_version,
    to_utc,
    tumbling_windows,
    window_features,
)
from jerisk.monitoring.rules import (
    CLAIM_EXPIRY,
    CLAIMED,
    CLAIMED_AT_TAG,
    EVENT_TAG,
    FAILED,
    LATE_LOOKUP_REASONS,
    MAX_ATTEMPTS,
    SUBMITTED,
    TRAINING,
    ClaimedEvent,
    RetrainDecisionFailed,
    active_events,
    claim_stamp,
    decide_and_claim,
    expired_registrations,
    expiry_anchor,
    is_expired,
    mark_failed,
    mark_submitted,
    record_decision_error,
    record_registry_outcome,
    record_state_read_failure,
    resubmit,
)
from jerisk.registry import (
    PACKAGE_DIR,
    PRODUCTION_ALIAS,
    REGISTERED_MODEL,
    ArtifactTransferError,
    ReferenceBundle,
    calibration_half,
    code_digest,
    download_keeping_transfer_errors,
    load_reference_bundle_at,
    promotion_lock,
)
from jerisk.training.flow import DEFAULT_CACHE_DIR, training_flow
from jerisk.training.risk_model import RiskModel

logger = logging.getLogger(__name__)

DATA, PERFORMANCE = "data", "performance"
UNAVAILABLE = "unavailable"
# The model version of a window written ``unavailable`` before its scoring version could be
# determined. Registered versions are integers written as strings and ``scoring_version``
# refuses anything else, so this value never names a real version; nothing loads a model,
# a bundle or a reference under it.
UNKNOWN_MODEL_VERSION = "unknown"

# First-digit threshold (study 2026-12-04, full DIB data, 2024 replay in 600-entry windows): no
# candidate kept its alarm rate on unmodified 2024 evaluation windows (which contain native DIB
# label-1 entries) at or below the pre-set 5%; the best, the MAD calibration of Task 4b, alarmed
# on 12.7%. The digit test is therefore recorded with its threshold, available to the
# dashboard, but does not alert. The decision is stored literally on the threshold row.
DIGIT_ALERTS = False
DIGIT_DECISION = "false_alarm_rate_above_bound"


@dataclass
class MonitoringRun:
    data_passes: list[datetime] = field(default_factory=list)  # window ends written this run
    performance_passes: list[datetime] = field(default_factory=list)
    retraining_event: int | None = None  # the retraining event claimed this run, if any


class Unavailable(Exception):
    """A pass that cannot be computed for a permanent reason; ``code`` is written literally at
    each raise site and stored as ``details.reason`` (never derived from a message)."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class FailureWritten(Exception):
    """A pass written ``unavailable`` because of an error in this code rather than bad input
    (``processing_failed``, ``window_load_failed``). Raised ``from`` that error once its rows
    are written; ``run_monitoring_once`` counts the pass, carries on, and raises the original
    error after both loops so the Prefect run ends Failed. ``written`` is the pass's result."""

    def __init__(self, written: bool):
        super().__init__(written)
        self.written = written


class RegistryRunMissing(MlflowException):
    """A registered version names a tracking run that returned HTTP 404."""


class RegistryTransientAnswer(Exception):
    """The MLflow tracking server answered a registry read with an HTTP status that
    ``REGISTRY_STATUS_TABLE`` marks transient (408, 429, any 5xx). Raised only by
    ``_registry_read``, from the ``MlflowException`` MLflow made of that answer. ``status`` is
    the real HTTP status, read through ``_verify_rest_response_keeping_status``."""

    def __init__(self, status: int):
        super().__init__(status)
        self.status = status


# Failures that may clear on their own (the database, the MLflow server or the network
# unreachable): nothing is written, the run stops preparing windows and the next run retries
# from the same window. Every other failure is permanent (see ``run_monitoring_once``).
# ``RetryError``: MLflow retries HTTP 408/429/5xx answers itself and raises it once its retries
# are spent. SQLAlchemy's database errors are classified by ``_is_transient_database_error``,
# not listed here: an ``OperationalError`` can also be a permanent statement failure.
# A body cut short after the server answered is a transport interruption: requests raises
# ``ChunkedEncodingError`` (over urllib3's ``ProtocolError`` / ``IncompleteRead``, for a chunked
# or a Content-Length body alike); the ledger download raises ``DownloadInterrupted``, a
# ``ConnectionError``. requests' ``ContentDecodingError`` is not listed: it is raised for a
# complete body that does not decode, which is corrupt content. ``RegistryTransientAnswer``:
# a registry read answered with a transient HTTP status (``REGISTRY_STATUS_TABLE``). A TLS
# failure other than a disconnect is never transient, whatever wraps it (``_tls_failure``).
TRANSIENT_ERRORS = (
    sa.exc.DisconnectionError,
    sa.exc.TimeoutError,
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
    requests.exceptions.RetryError,
    requests.exceptions.ChunkedEncodingError,
    urllib3.exceptions.ProtocolError,
    http.client.IncompleteRead,
    RegistryTransientAnswer,
    ConnectionError,
    TimeoutError,
)
_MISSING = ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)
PROCESSING_FAILED = "processing_failed"  # any permanent error without a more specific code

# The same SQLSTATE rule as the monitoring container (monitoring/app.py), which cannot import
# this module. Classes: 08 connection exception, 53 insufficient resources. Codes: 57P01
# admin shutdown, 57P02 crash shutdown, 57P03 cannot connect now, 40001 serialization
# failure, 40P01 deadlock detected. Every other SQLSTATE is a permanent statement failure
# (for example 55000 object not in prerequisite state, 58P01 undefined file).
TRANSIENT_SQLSTATE_CLASSES = ("08", "53")
TRANSIENT_SQLSTATES = ("57P01", "57P02", "57P03", "40001", "40P01")

# MLflow error codes that only name a temporary condition: the codes whose HTTP status is in
# MLflow's own retry set (mlflow.utils.request_utils._TRANSIENT_FAILURE_RESPONSE_CODES: 408,
# 429, 500, 502, 503, 504), except those of status 500. ``INTERNAL_ERROR`` is the default code
# of every ``MlflowException``, and ``INVALID_STATE`` and ``DATA_LOSS`` are not temporary.
MLFLOW_RETRY_ERROR_CODES = frozenset(
    {"TEMPORARILY_UNAVAILABLE", "DEADLINE_EXCEEDED", "REQUEST_LIMIT_EXCEEDED", "RESOURCE_EXHAUSTED"}
)
HTTP_RETRY_STATUSES = (408, 429)  # with every status >= 500, as MLflow retries them

# How a registry read (``_registry_read``) treats the HTTP answer of the tracking server, by its
# real status; the first row that holds the status wins. ``transient``: nothing is written and
# the next run asks again. ``registry_denied``. ``not_found``: ``model_missing`` for the reads
# that resolve the version (the version lookup and the ``models:/`` repository, whose reads ask
# for that same version: ``_model_repository``), ``processing_failed`` for the run lookup, a
# run the registered version names. ``registry_unusable``: the configured registry address
# does not serve this client's request (any other 4xx; a 2xx or 3xx answer the client cannot
# use, such as a 200 that is not JSON, or one MLflow accepts but that does not hold the entity
# asked for: ``_model_version``, ``_tracking_run``, ``_model_repository``). The README states
# the same rows.
REGISTRY_STATUS_TABLE = (
    ((401, 403), "registry_denied"),
    ((404,), "not_found"),
    (HTTP_RETRY_STATUSES, "transient"),
    (range(500, 600), "transient"),
    (range(400, 500), "registry_unusable"),
    (range(200, 400), "registry_unusable"),
)


def registry_status_outcome(status: int) -> str:
    """The ``REGISTRY_STATUS_TABLE`` outcome of HTTP ``status``."""
    for statuses, outcome in REGISTRY_STATUS_TABLE:
        if status in statuses:
            return outcome
    raise ValueError(f"HTTP status {status} has no registry outcome")


# The real HTTP status of an answer MLflow refused. MLflow's ``verify_rest_response`` turns a
# non-2xx answer into an ``MlflowException`` whose code does not say its status: a plain-text
# 405 or 410 gets ``INTERNAL_ERROR`` (``get_error_code`` falls back to it,
# ``mlflow/exceptions.py:62-65``), the code of a plain 500 too; a JSON answer keeps the server's
# own code whatever its status. So ``verify_rest_response`` is wrapped once, here: inside
# ``_registry_read`` only (the context variable is ``None`` everywhere else, so nothing is
# recorded), each exception it raises is recorded with the status of the response it refused.
# ``call_endpoint`` looks ``verify_rest_response`` up in its module at each call
# (``mlflow/utils/rest_utils.py:765``), so the wrapper sees every registry and tracking read.
# A context variable keeps concurrent reads in other threads or tasks apart. The exhaustive
# status test (tests/test_monitoring_metrics.py) fails if an MLflow upgrade changes this path.
_REGISTRY_ANSWERS: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "registry_answers", default=None
)
_MLFLOW_VERIFY_REST_RESPONSE = getattr(
    rest_utils.verify_rest_response, "mlflow_original", rest_utils.verify_rest_response
)


def _verify_rest_response_keeping_status(response, endpoint, *args, **kwargs):
    """MLflow's ``verify_rest_response``, recording the status of a refused answer inside a
    registry read (``_REGISTRY_ANSWERS``)."""
    try:
        return _MLFLOW_VERIFY_REST_RESPONSE(response, endpoint, *args, **kwargs)
    except Exception as exc:
        answers = _REGISTRY_ANSWERS.get()
        if answers is not None:
            answers[id(exc)] = (exc, response.status_code)
        raise


_verify_rest_response_keeping_status.mlflow_original = _MLFLOW_VERIFY_REST_RESPONSE
rest_utils.verify_rest_response = _verify_rest_response_keeping_status


def _is_transient_database_error(exc: BaseException) -> bool:
    """A SQLAlchemy database error that may clear on its own.

    Transient: a connection SQLAlchemy invalidated (a DBAPI disconnect), a SQLSTATE in
    ``TRANSIENT_SQLSTATE_CLASSES`` or ``TRANSIENT_SQLSTATES``, or an ``OperationalError`` /
    ``InterfaceError`` that carries no SQLSTATE at all: psycopg sets none when no session was
    established, whether the server never answered (refused, reset, timed out) or refused the
    connection (a wrong password or a missing database also arrive this way). It is retried
    because, without a connection, nothing can be written, not even an ``unavailable`` row.
    psycopg does not tell these cases apart. A wrong password or a missing database needs an
    operator to fix the configuration; until then no window can be recorded in that database,
    and the same error is logged on every run. The SQLSTATE is read from the driver error
    (``orig.sqlstate``, psycopg 3), never from a message.
    """
    if not isinstance(exc, sa.exc.DBAPIError):
        return False
    if exc.connection_invalidated:
        return True
    sqlstate = getattr(exc.orig, "sqlstate", None)
    if sqlstate is None:
        return isinstance(exc, sa.exc.OperationalError | sa.exc.InterfaceError)
    return sqlstate[:2] in TRANSIENT_SQLSTATE_CLASSES or sqlstate in TRANSIENT_SQLSTATES


def _is_retry_status(status: int) -> bool:
    return status >= 500 or status in HTTP_RETRY_STATUSES


def _is_server_error(exc: BaseException) -> bool:
    """A temporary answer from a dependency that did answer.

    - MLflow: a ``RestException`` whose server error code maps to HTTP 5xx, or any
      ``MlflowException`` whose code is in ``MLFLOW_RETRY_ERROR_CODES`` (MLflow's download
      executor re-raises a transfer's code on a plain ``MlflowException``, without the cause).
    - An artifact store: a ``requests.HTTPError`` with a retry status.
    - The ledger download: a ``DownloadHTTPError`` with a retry status, or a ``URLError``
      whose reason is a timeout, a refused or reset connection, a TLS disconnect
      (``SSLEOFError``, ``SSLZeroReturnError``) or a temporary DNS failure (``EAI_AGAIN``). An
      HTTP 4xx answer stays permanent.
    """
    if isinstance(exc, RestException) and exc.get_http_status_code() >= 500:
        return True
    if isinstance(exc, MlflowException) and exc.error_code in MLFLOW_RETRY_ERROR_CODES:
        return True
    if isinstance(exc, requests.exceptions.HTTPError) and exc.response is not None:
        return _is_retry_status(exc.response.status_code)
    if isinstance(exc, DownloadHTTPError):
        return _is_retry_status(exc.status)
    if isinstance(exc, urllib.error.HTTPError):
        return _is_retry_status(exc.code)
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, socket.gaierror):
            return reason.errno == socket.EAI_AGAIN
        return isinstance(reason, (TimeoutError, ConnectionError, *_SSL_DISCONNECTS))
    return False


# Wrapper types that chain the error they wrap implicitly (raised inside ``except``, so the
# wrapped error is their ``__context__``): MLflow's REST client (``rest_utils.http_request``),
# requests (``SSLError`` raised while handling urllib3's ``MaxRetryError``), urllib3 (its
# ``SSLError`` raised while handling ``ssl``'s) and urllib (``URLError``).
_IMPLICIT_WRAPPERS = (
    MlflowException,
    requests.exceptions.RequestException,
    urllib3.exceptions.HTTPError,
    urllib.error.URLError,
)
# The TLS errors, and the disconnects that alone make one transient.
_TLS_ERRORS = (ssl.SSLError, requests.exceptions.SSLError, urllib3.exceptions.SSLError)
_SSL_DISCONNECTS = (ssl.SSLEOFError, ssl.SSLZeroReturnError)
_TLS_DISCONNECTS = (*_SSL_DISCONNECTS, ConnectionResetError, BrokenPipeError, TimeoutError)


def _wrapped_errors(exc: BaseException, into_transfers: bool = True):
    """``exc`` and the errors it wraps: ``__cause__``, the exceptions among its ``args``, a
    ``reason`` that is an exception (``URLError``, urllib3's ``MaxRetryError``), the ``errors``
    of an ``ArtifactTransferError`` (unless ``into_transfers`` is False), and ``__context__``
    only for an ``_IMPLICIT_WRAPPERS``.

    The implicit context of any other error is not followed: it is whatever was being handled
    when that error was raised, not what it wraps. A database error raised while writing a
    ``tls_untrusted`` pass (inside ``except Unavailable``) has that refusal as its context, and
    must still be judged on its own. For the same reason an ``Unavailable`` or a
    ``FailureWritten`` below ``exc`` (a verdict already written, never a wrapped transport
    error) is not entered."""
    seen: set[int] = set()
    pending: list[BaseException | None] = [exc]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        if current is not exc and isinstance(current, Unavailable | FailureWritten):
            continue
        seen.add(id(current))
        yield current
        pending.append(current.__cause__)
        if isinstance(current, _IMPLICIT_WRAPPERS):
            pending.append(current.__context__)
        pending += [arg for arg in current.args if isinstance(arg, BaseException)]
        reason = getattr(current, "reason", None)
        if isinstance(reason, BaseException):
            pending.append(reason)
        if into_transfers and isinstance(current, ArtifactTransferError):
            pending += current.errors


def _tls_failure(exc: BaseException) -> str | None:
    """The literal code of a permanent TLS failure wrapped by ``exc``, or None.

    - ``tls_untrusted``: a certificate the client refused (``ssl.SSLCertVerificationError``).
      Verification refuses the same certificate on every attempt.
    - ``tls_failed``: any other TLS error (requests', urllib3's or ``ssl``'s ``SSLError``) that
      wraps no typed disconnect (``_TLS_DISCONNECTS``): a wrong protocol version (an
      ``https://`` URL on a plain HTTP port), a handshake alert, a client certificate required.
      These are configuration errors that fail the same way every time.
    - None: no TLS error, or a TLS disconnect (EOF, reset, broken pipe, timeout), which stays
      transient.

    Both are permanent even though requests reports them as a ``ConnectionError``. Each file
    transfer of an ``ArtifactTransferError`` is judged on its own, so a disconnect only excuses
    the TLS error it wraps: one permanent TLS failure in any transfer makes the whole download
    permanent, even if another transfer timed out (``tls_untrusted`` before ``tls_failed``)."""
    errors = list(_wrapped_errors(exc, into_transfers=False))
    codes = [
        _tls_failure(transfer)
        for error in errors
        if isinstance(error, ArtifactTransferError)
        for transfer in error.errors
    ]
    if any(isinstance(e, ssl.SSLCertVerificationError) for e in errors):
        codes.append("tls_untrusted")
    elif any(isinstance(e, _TLS_ERRORS) for e in errors) and not any(
        isinstance(e, _TLS_DISCONNECTS) for e in errors
    ):
        codes.append("tls_failed")
    if "tls_untrusted" in codes:
        return "tls_untrusted"
    if "tls_failed" in codes:
        return "tls_failed"
    return None


def _raise_if_tls_failed(exc: BaseException) -> None:
    """Raise ``Unavailable`` with the literal code of a permanent TLS failure (``_tls_failure``);
    return otherwise."""
    code = _tls_failure(exc)
    if code == "tls_untrusted":
        raise Unavailable("tls_untrusted") from exc
    if code == "tls_failed":
        raise Unavailable("tls_failed") from exc


def _is_transient(exc: BaseException) -> bool:
    """True when ``exc`` or an exception it was raised from may clear on its own.

    That is a ``TRANSIENT_ERRORS``, a transient database error, a temporary answer
    (``_is_server_error``), or an ``ArtifactTransferError`` with at least one transient
    transfer. MLflow wraps an unreachable server in ``MlflowException`` (with the ``requests``
    error as ``__cause__`` for a timeout, as the implicit ``__context__`` otherwise), so the
    chain is followed rather than the outer type alone. A permanent TLS failure
    (``_tls_failure``) is never transient, checked first because requests reports it as a
    ``ConnectionError``. An ``Unavailable`` or a ``RegistryRunMissing`` ends the walk: it is a
    decision already made, and
    a registry refusal is raised from MLflow's exception, whose code can look temporary (a JSON
    405 whose ``error_code`` is ``INTERNAL_ERROR``). Types, codes and statuses decide, never a
    message.
    """
    if _tls_failure(exc) is not None:
        return False
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, (Unavailable, RegistryRunMissing)):
            return False  # a failure already decided permanent, whatever it was raised from
        if (
            isinstance(current, TRANSIENT_ERRORS)
            or _is_transient_database_error(current)
            or _is_server_error(current)
        ):
            return True
        if isinstance(current, ArtifactTransferError) and any(
            _is_transient(error) for error in current.errors
        ):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def _is_missing(exc: BaseException) -> bool:
    return isinstance(exc, MlflowException) and exc.error_code == _MISSING


def _is_missing_artifact(exc: BaseException) -> bool:
    """A missing artifact: a local file, an MLflow ``RESOURCE_DOES_NOT_EXIST``, an HTTP 404 from
    an artifact store, or failed transfers that were all missing."""
    if isinstance(exc, ArtifactTransferError):
        return bool(exc.errors) and all(_is_missing_artifact(e) for e in exc.errors)
    if isinstance(exc, requests.exceptions.HTTPError) and exc.response is not None:
        return exc.response.status_code == 404
    return isinstance(exc, FileNotFoundError) or _is_missing(exc)


def _answered_status(exc: BaseException, answers: dict) -> int | None:
    """The HTTP status recorded for ``exc``, or for an error it was raised from, or ``None``
    when no answer of the tracking server is behind it."""
    seen = set()
    current = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        recorded = answers.get(id(current))
        if recorded is not None and recorded[0] is current:
            return recorded[1]
        current = current.__cause__ or current.__context__
    return None


def _registry_read(read: Callable[[], object], missing: str | None = None):
    """``read()``, a tracking or registry metadata read, with its failure classified at this
    call site, where it can only come from the tracking server or the way to it:

    - a permanent TLS failure is ``tls_untrusted`` or ``tls_failed`` (``_raise_if_tls_failed``);
    - an HTTP answer, plain text or JSON, is classified by its real status alone
      (``REGISTRY_STATUS_TABLE``): transient raises ``RegistryTransientAnswer``; 401 and 403
      are ``registry_denied``; 404 is ``missing`` when the caller names one, and otherwise raises
      ``RegistryRunMissing`` from the original exception (``processing_failed``); any other 4xx, and a 2xx or 3xx answer the client
      cannot use, is ``registry_unusable``. A JSON 500 is a server failure even though its
      ``error_class`` is ``CLIENT_INTERNAL_ERROR``: the MLflow server wraps any unexpected
      exception as ``INTERNAL_ERROR`` (``mlflow/store/db/utils.py:189-191``) and serializes it
      with that default class (``mlflow/exceptions.py:104-108``) and status 500
      (``mlflow/server/handlers.py:1444-1447``);
    - a 200 MLflow accepted but whose JSON has a field of the wrong type (protobuf's
      ``ParseError``) is ``registry_unusable``;
    - without an HTTP answer: a transient failure propagates as it is (a refused connection
      included: MLflow's transport wrapper keeps the requests error as its implicit
      ``__context__``, ``rest_utils.py:398``); ``RESOURCE_DOES_NOT_EXIST`` from a store read
      without HTTP (a ``sqlite:`` tracking URI) is ``missing`` when the caller names one; an
      ``MlflowException`` with MLflow's default
      ``error_class`` ``CLIENT_INTERNAL_ERROR`` is ``registry_unusable`` (a redirect loop,
      wrapped at ``rest_utils.py:398``; a download URI whose scheme has no artifact
      repository); anything else propagates (``processing_failed``).

    Refusals are dependency refusals, not errors in this code, so they do not fail the run."""
    answers: dict = {}
    token = _REGISTRY_ANSWERS.set(answers)
    try:
        return read()
    except Exception as exc:
        _raise_if_tls_failed(exc)
        status = _answered_status(exc, answers)
        if status is not None:
            outcome = registry_status_outcome(status)
            if outcome == "transient":
                raise RegistryTransientAnswer(status) from exc
            if outcome == "registry_denied":
                raise Unavailable("registry_denied") from exc
            if outcome == "registry_unusable":
                raise Unavailable("registry_unusable") from exc
            if missing is not None:  # outcome "not_found"
                raise Unavailable(missing) from exc
            raise RegistryRunMissing(
                "The registered version references a missing tracking run (HTTP 404).",
                error_code=RESOURCE_DOES_NOT_EXIST,
            ) from exc
        if isinstance(exc, ParseError):  # a 200 MLflow accepted but could not parse
            raise Unavailable("registry_unusable") from exc
        if _is_transient(exc) or not isinstance(exc, MlflowException):
            raise
        if missing is not None and exc.error_code == _MISSING:  # a store read without HTTP
            raise Unavailable(missing) from exc
        if exc.error_class == "CLIENT_INTERNAL_ERROR":
            raise Unavailable("registry_unusable") from exc
        raise
    finally:
        _REGISTRY_ANSWERS.reset(token)


def _model_version(client: mlflow.MlflowClient, version: str):
    """The registered version (``_registry_read``), with an HTTP 404 answer as
    ``model_missing``. MLflow accepts a 200 whose body is empty or ``200 OK`` as ``{}``
    (``mlflow/utils/rest_utils.py:451-455``) and ignores unknown keys, which gives an empty
    version: a version that is not the one asked for, or names no run, is
    ``registry_unusable``. Anything else that is neither transient nor a refusal is written
    ``processing_failed`` by the pass."""
    found = _registry_read(
        lambda: client.get_model_version(REGISTERED_MODEL, version), missing="model_missing"
    )
    if (
        found.name != REGISTERED_MODEL
        or str(found.version) != str(version)
        or not isinstance(found.run_id, str)
        or not found.run_id
    ):
        raise Unavailable("registry_unusable")
    return found


def _tracking_run(client: mlflow.MlflowClient, run_id: str):
    """``client.get_run(run_id)`` through ``_registry_read``; a run that is not the one asked
    for (an empty answer included, as in ``_model_version``) is ``registry_unusable``."""
    run = _registry_read(lambda: client.get_run(run_id))
    if run.info.run_id != run_id:
        raise Unavailable("registry_unusable")
    return run


def _model_repository(version: str):
    """The ``models:/`` artifact repository of version ``version``. Building it is a registry
    read: it resolves the version's download URI (``registered-models/get``,
    ``model-versions/get-download-uri``), so a 404 means the version is not, or no longer, in
    the registry: ``model_missing``, as for the version lookup. An empty download URI (a 200
    ``{}``) is ``registry_unusable``: MLflow would make a local repository of the working
    directory from it."""
    repo = _registry_read(
        lambda: get_artifact_repository(f"models:/{REGISTERED_MODEL}/{version}"),
        missing="model_missing",
    )
    target = repo  # followed down as ``download_keeping_transfer_errors`` does
    while getattr(target, "repo", None) is not None:
        target = target.repo
    if not target.artifact_uri:
        raise Unavailable("registry_unusable")
    return repo


def load_scoring_model(version: str) -> RiskModel:
    """The packaged ``RiskModel`` of ``je-risk`` version ``version``, built from this code."""
    client = mlflow.MlflowClient()
    run_id = _model_version(client, version).run_id
    tag = _tracking_run(client, run_id).data.tags.get("code_digest")
    if tag != code_digest(PACKAGE_DIR):
        raise Unavailable("code_digest_mismatch")
    try:
        # Downloaded here rather than by ``load_model("models:/...")`` so that a failed file
        # transfer keeps its type (``download_keeping_transfer_errors``). The model is fully
        # unpickled in memory once loaded, so its directory can go.
        repo = _model_repository(version)
        with tempfile.TemporaryDirectory() as tmp:
            local = download_keeping_transfer_errors(repo, "", tmp)
            return mlflow.pyfunc.load_model(local).unwrap_python_model()
    except Unavailable:
        raise
    except Exception as exc:
        _raise_if_tls_failed(exc)
        if _is_transient(exc):
            raise
        # Anything else is permanent: a malformed or missing MLmodel, an unpickling or import
        # error of python_model.pkl, an artifact the store refuses for good (HTTP 403/404).
        raise Unavailable("model_invalid") from exc


def load_version_bundle(version: str) -> ReferenceBundle:
    """The reference bundle of version ``version``. The version and run lookups go through the
    registry call sites (``_model_version``, ``_tracking_run``); then a missing
    (``bundle_missing``) or malformed (``bundle_invalid``) bundle, or a permanent TLS failure
    (``tls_untrusted``, ``tls_failed``), is reported as unavailable; transient failures
    (``_is_transient``) propagate and are retried."""
    client = mlflow.MlflowClient()
    run_id = _model_version(client, version).run_id
    artifact_uri = _tracking_run(client, run_id).info.artifact_uri
    if not artifact_uri:
        raise Unavailable("registry_unusable")
    try:
        return load_reference_bundle_at(artifact_uri)
    except Exception as exc:
        _raise_if_tls_failed(exc)
        if _is_transient(exc):
            raise
        if _is_missing_artifact(exc):
            raise Unavailable("bundle_missing") from exc
        # Anything else is permanent: invalid JSON (nested too deep included), a missing key, a
        # value out of range or beyond float range, a digit profile of the wrong layout or not a
        # distribution, an unreadable parquet, an artifact the store refuses for good.
        raise Unavailable("bundle_invalid") from exc


def check_holdout_identity(version: str, holdout_lines: pd.DataFrame) -> None:
    """Refuse a holdout that is not the one the version's run was evaluated on."""
    client = mlflow.MlflowClient()
    run = _tracking_run(client, _model_version(client, version).run_id)
    expected = run.data.tags.get("holdout_hash", "")
    if not expected:
        raise Unavailable("holdout_unverified")
    if entry_ids_hash(holdout_lines["posting_id"]) != expected:
        raise Unavailable("holdout_mismatch")


def load_calibration_holdout(version: str, data_path: Path | None = None) -> pd.DataFrame:
    """The frozen 2023 holdout (training's split of the DIB ledger), checked against the
    version's ``holdout_hash`` tag. ``data_path`` defaults to the checksum-verified download."""
    try:
        path = data_path if data_path is not None else fetch_dib(DEFAULT_CACHE_DIR)
    except Exception as exc:
        _raise_if_tls_failed(exc)  # the ledger host's TLS
        raise
    _train, holdout, _ = holdout_split(split_by_year(load_ledger(path))[0])
    check_holdout_identity(version, holdout)
    return holdout


def _label_delay_sec() -> int:
    return int(os.environ.get("LABEL_DELAY_SEC", str(DEFAULT_LABEL_DELAY_SEC)))


FEATURE_CHUNK_ROWS = 2_000


def _insert_features(conn, table, features: pd.DataFrame, fixed: Callable[[str], dict]) -> None:
    """Insert one row per entry of ``features`` (JSON ``features`` column), ``FEATURE_CHUNK_ROWS``
    at a time, so a large table (the 40,851-entry reference) is never held as one list of
    Python dicts."""
    for start in range(0, len(features), FEATURE_CHUNK_ROWS):
        chunk = features.iloc[start : start + FEATURE_CHUNK_ROWS]
        conn.execute(
            table.insert(),
            [
                {**fixed(str(pid)), "posting_id": str(pid), "features": record}
                for pid, record in zip(chunk.index, as_json_records(chunk))
            ],
        )


def _reference_exists(conn, version: str) -> bool:
    refs = t.monitoring_references
    return (
        conn.execute(sa.select(refs.c.model_version).where(refs.c.model_version == version)).first()
        is not None
    )


def _insert_reference(
    conn, version: str, bundle: ReferenceBundle, model: RiskModel, now: datetime
) -> bool:
    """The version's reference feature table, written once per version; True when written.

    The indicator columns (0/1 flags the worker accepts as booleans) are declared from the
    model's feature definition, never inferred from the values observed in the reference.
    """
    reference = bundle.reference_features
    numerical, categorical = feature_kinds(reference)
    declared = set(indicator_columns(model.reference, set(model.tiers)))
    indicators = [c for c in categorical if c in declared]
    inserted = conn.execute(
        t.insert_ignoring_conflicts(conn, t.monitoring_references).returning(
            t.monitoring_references.c.model_version
        ),
        {
            "model_version": version,
            "numerical_columns": numerical,
            "categorical_columns": categorical,
            "indicator_columns": indicators,
            "created_at": now,
        },
    ).first()
    if inserted is None:
        return False
    _insert_features(
        conn, t.monitoring_reference_rows, reference, lambda pid: {"model_version": version}
    )
    return True


@dataclass(frozen=True)
class Calibration:
    """Normal windows of a version for the drift-share threshold, or why there are none."""

    features: pd.DataFrame | None  # label-0 calibration entries, as the version's model sees them
    windows: list[list[str]]  # posting ids of each calibration window
    reason: str | None  # literal code when unavailable


def prepare_calibration(model: RiskModel, holdout_lines: pd.DataFrame) -> Calibration:
    """``CALIBRATION_N_WINDOWS`` windows of ``CALIBRATION_WINDOW`` label-0 entries of the
    calibration half of the holdout, drawn as the MAD threshold draws its windows."""
    population = clean_entry_amounts(calibration_half(holdout_lines)).index
    lines = holdout_lines[holdout_lines["posting_id"].isin(population)]
    try:
        features = model.features(lines[list(TRAINING_COLUMNS)])
    except ValueError:
        return Calibration(None, [], "features_unavailable")
    ids = np.asarray([str(p) for p in population], dtype=object)
    windows = [[str(p) for p in w] for w in calibration_windows(ids)]
    return Calibration(features, windows, None)


def _insert_calibration(conn, version: str, calibration: Calibration, now: datetime) -> None:
    n = 0 if calibration.features is None else len(calibration.features)
    conn.execute(
        t.monitoring_calibrations.insert(),
        {
            "model_version": version,
            "status": "ok" if calibration.reason is None else UNAVAILABLE,
            "q": CALIBRATION_Q,
            "n_windows": CALIBRATION_N_WINDOWS,
            "window_size": CALIBRATION_WINDOW,
            "seed": CALIBRATION_SEED,
            "n_population": n,
            "details": {} if calibration.reason is None else {"reason": calibration.reason},
            "created_at": now,
        },
    )
    if calibration.reason is not None:
        return
    _insert_features(
        conn,
        t.monitoring_calibration_rows,
        calibration.features,
        lambda pid: {"model_version": version},
    )
    conn.execute(
        t.monitoring_calibration_windows.insert(),
        [
            {"model_version": version, "window_index": i, "posting_ids": ids}
            for i, ids in enumerate(calibration.windows)
        ],
    )


def _insert_pass(
    conn, window: Window, kind: str, version: str, status: str, n: int, now, details=None
) -> bool:
    """Insert the pass row; False when it already existed (the pass is then skipped)."""
    passes = t.monitoring_passes
    inserted = conn.execute(
        t.insert_ignoring_conflicts(conn, passes).returning(passes.c.window_end),
        {
            "window_end": window.end,
            "kind": kind,
            "window_start": window.start,
            "model_version": version,
            "status": status,
            "n_entries": n,
            "prepared_at": now,
            "details": details or {},
        },
    ).first()
    return inserted is not None


def _metric(window: Window, kind: str, metric: str, value, status: str, details: dict) -> dict:
    return {
        "window_end": window.end,
        "kind": kind,
        "metric": metric,
        "value": None if value is None else float(value),
        "status": status,
        "details": details,
    }


def _unavailable_data_pass(engine, window, version, n, details, reason, now) -> bool:
    details = {**details, "reason": reason}
    with engine.begin() as conn:
        if not _insert_pass(conn, window, DATA, version, UNAVAILABLE, n, now, {"reason": reason}):
            return False
        conn.execute(
            t.monitoring_metrics.insert(),
            [
                _metric(window, DATA, "n_entries", n, UNAVAILABLE, details),
                _metric(window, DATA, "digit_mad", None, UNAVAILABLE, details),
            ],
        )
    return True


@dataclass(frozen=True)
class DigitThreshold:
    """A version's first-digit MAD threshold as monitoring uses it, or why there is none."""

    value: float | None
    reason: str | None  # literal code when unavailable


def prepare_digit_threshold(bundle: ReferenceBundle, holdout_lines: pd.DataFrame) -> DigitThreshold:
    """``calibrate_mad_threshold`` on the label-0 entries of the holdout's calibration half, as
    Task 4b's bundle does (same population, 200 windows of 300, q 0.99, seed 0).

    A calibration that cannot be computed from this data (no usable entry amounts, a profile
    that is not a distribution) is permanent: only the digit threshold is unavailable
    (``threshold_unavailable``), and the window keeps its drift and performance passes.
    """
    try:
        amounts = clean_entry_amounts(calibration_half(holdout_lines))
        return DigitThreshold(calibrate_mad_threshold(amounts, bundle.digit_profile), None)
    except ValueError:
        return DigitThreshold(None, "threshold_unavailable")


def _digit_threshold_row(conn, version: str):
    th = t.monitoring_thresholds
    return conn.execute(
        sa.select(th.c.value, th.c.status).where(
            th.c.model_version == version, th.c.metric == "digit_mad"
        )
    ).first()


def _insert_digit_threshold(conn, version: str, threshold: DigitThreshold, now) -> bool:
    """The version's ``digit_mad`` threshold row, written once; True when written."""
    reason = DIGIT_DECISION if threshold.reason is None else threshold.reason
    th = t.monitoring_thresholds
    inserted = conn.execute(
        t.insert_ignoring_conflicts(conn, th).returning(th.c.model_version),
        {
            "model_version": version,
            "metric": "digit_mad",
            "value": threshold.value,
            "status": "ok" if threshold.reason is None else UNAVAILABLE,
            "alerts": DIGIT_ALERTS,
            "q": CALIBRATION_Q,
            "n_windows": CALIBRATION_N_WINDOWS,
            "window_size": CALIBRATION_WINDOW,
            "seed": CALIBRATION_SEED,
            "details": {"reason": reason, "source": "calibrate_mad_threshold"},
            "created_at": now,
        },
    ).first()
    return inserted is not None


def _digit_metric(window: Window, metrics, threshold: float | None, details: dict) -> dict:
    digit = metrics.digit
    details = {**details, "alerts": DIGIT_ALERTS}
    if digit is None:
        reason = {"reason": metrics.digit_reason}
        return _metric(window, DATA, "digit_mad", None, UNAVAILABLE, {**details, **reason})
    used = {} if threshold is None else {"mad_threshold": threshold}
    return _metric(
        window, DATA, "digit_mad", digit.mad, digit.status, {**details, "n": digit.n, **used}
    )


def data_pass(
    engine: Engine,
    window: Window,
    now: datetime,
    load_model: Callable[[str], RiskModel],
    load_bundle: Callable[[str], ReferenceBundle],
    load_holdout: Callable[[str], pd.DataFrame],
) -> bool:
    """Prepare ``window`` for Evidently and write its ``data`` metrics, once.

    A window below ``MIN_ENTRIES`` is ``insufficient_data`` without any model or bundle access:
    its entries and scores are stored (for label coverage later) with empty features. A
    permanent failure writes the pass as ``unavailable``: with its literal code for an
    ``Unavailable``, as ``processing_failed`` for any other permanent error once the scoring
    version is known (checking the version's reference, loading its bundle or model, and so
    on), and as ``window_load_failed`` under ``UNKNOWN_MODEL_VERSION`` only for one raised
    while reading the window or choosing its version; for those two codes
    ``FailureWritten`` is raised once the rows are written, as for a calibration written
    ``processing_failed``. A transient failure (``_is_transient``) propagates and nothing is
    written.
    """
    try:
        with engine.connect() as conn:
            data = load_window(conn, window, now)
            version = scoring_version(data.entries["model_version"])
    except Exception as exc:
        if _is_transient(exc):
            raise
        logger.exception(
            "window %s could not be read before its scoring version was known; written "
            "unavailable under model version %r",
            window.end,
            UNKNOWN_MODEL_VERSION,
        )
        details = {"model_version": UNKNOWN_MODEL_VERSION}
        written = _unavailable_data_pass(
            engine,
            window,
            UNKNOWN_MODEL_VERSION,
            window.n_entries,
            details,
            "window_load_failed",
            now,
        )
        raise FailureWritten(written) from exc
    # From here on the scoring version is known: a failure is stored under it, never under
    # UNKNOWN_MODEL_VERSION.
    details: dict = {"model_version": version}
    n = window.n_entries
    loaders = (load_model, load_bundle, load_holdout)
    try:
        n = len(data.entries)
        counts = data.entries["model_version"].value_counts().items()
        details = {**details, "versions": {str(k): int(v) for k, v in counts}}
        with engine.connect() as conn:
            reference_exists = _reference_exists(conn, version)
            stored_digit = _digit_threshold_row(conn, version)
        return _prepare_data_pass(
            engine, window, now, data, version, (reference_exists, stored_digit), details, loaders
        )
    except FailureWritten:
        raise
    except Exception as exc:
        if _is_transient(exc):
            raise
        logger.exception(
            "data pass of window %s failed permanently; written unavailable", window.end
        )
        written = _unavailable_data_pass(
            engine, window, version, n, details, PROCESSING_FAILED, now
        )
        raise FailureWritten(written) from exc


def _prepare_data_pass(
    engine: Engine,
    window: Window,
    now: datetime,
    data: WindowData,
    version: str,
    stored: tuple,
    details: dict,
    loaders: tuple,
) -> bool:
    """The body of ``data_pass`` once the scoring version is known.

    ``stored`` is what the database already holds for the version: whether its reference
    exists, and its ``digit_mad`` threshold row (None when there is none yet). The holdout is
    loaded only when one of them is missing. A permanent failure while loading it or
    calibrating from it makes only the missing calibration ``unavailable`` (its literal code,
    or ``processing_failed``, which then raises ``FailureWritten`` once that row is written);
    the window itself is still measured, and later windows read the stored row.
    """
    load_model, load_bundle, load_holdout = loaders
    reference_exists, stored_digit = stored
    n = len(data.entries)
    scores = data.entries.set_index("posting_id")["score"]

    calibration_error: Exception | None = None
    digit_error: Exception | None = None
    digit_threshold = None  # prepared in this pass when the version has no stored row yet
    if n < MIN_ENTRIES:
        metrics = compute_data_metrics(data, None, None)
        bundle, model, features, calibration, mad_threshold = None, None, None, None, None
    else:
        try:
            bundle, model = load_bundle(version), load_model(version)
            if list(bundle.reference_features.columns) != model.feature_columns:
                raise Unavailable("reference_mismatch")
            try:
                features = window_features(data.entries, model)
            except ValueError as exc:
                raise Unavailable("features_unavailable") from exc
        except Unavailable as exc:
            logger.warning("window %s unavailable: %s", window.end, exc.code)
            return _unavailable_data_pass(engine, window, version, n, details, exc.code, now)
        calibration = None
        if not reference_exists or stored_digit is None:
            holdout, holdout_reason, holdout_error = None, None, None
            try:
                holdout = load_holdout(version)
            except Unavailable as exc:
                holdout_reason = exc.code
            except Exception as exc:
                if _is_transient(exc):
                    raise
                # The window itself is measured; only the version's calibrations are unavailable.
                logger.exception("holdout of version %s failed permanently", version)
                holdout_reason, holdout_error = PROCESSING_FAILED, exc
            if not reference_exists:
                calibration_error = holdout_error
                if holdout is None:
                    calibration = Calibration(None, [], holdout_reason)
                else:
                    try:
                        calibration = prepare_calibration(model, holdout)
                    except Exception as exc:
                        if _is_transient(exc):
                            raise
                        logger.exception("calibration of version %s failed permanently", version)
                        calibration = Calibration(None, [], PROCESSING_FAILED)
                        calibration_error = exc
            if stored_digit is None:
                digit_error = holdout_error
                if holdout is None:
                    digit_threshold = DigitThreshold(None, holdout_reason)
                else:
                    try:
                        digit_threshold = prepare_digit_threshold(bundle, holdout)
                    except Exception as exc:
                        if _is_transient(exc):
                            raise
                        logger.exception(
                            "first-digit calibration of version %s failed permanently", version
                        )
                        digit_threshold = DigitThreshold(None, PROCESSING_FAILED)
                        digit_error = exc
        if digit_threshold is not None:
            mad_threshold = digit_threshold.value
        else:
            mad_threshold = stored_digit.value if stored_digit.status == "ok" else None
        metrics = compute_data_metrics(data, bundle, mad_threshold)

    with engine.begin() as conn:
        reference_written = bundle is not None and _insert_reference(
            conn, version, bundle, model, now
        )
        if reference_written and calibration is not None:
            _insert_calibration(conn, version, calibration, now)
        # After the calibration row: monitoring_thresholds references monitoring_calibrations.
        digit_written = digit_threshold is not None and _insert_digit_threshold(
            conn, version, digit_threshold, now
        )
        written = _insert_pass(
            conn, window, DATA, version, metrics.drift_status, metrics.n_entries, now
        )
        if written:
            if features is None:
                rows = [
                    {
                        "window_end": window.end,
                        "posting_id": str(pid),
                        "score": float(score),
                        "features": {},
                    }
                    for pid, score in scores.items()
                ]
                conn.execute(t.monitoring_window_rows.insert(), rows)
            else:
                _insert_features(
                    conn,
                    t.monitoring_window_rows,
                    features,
                    lambda pid: {"window_end": window.end, "score": float(scores.loc[pid])},
                )
            conn.execute(
                t.monitoring_metrics.insert(),
                [
                    _metric(
                        window, DATA, "n_entries", metrics.n_entries, metrics.drift_status, details
                    ),
                    _digit_metric(window, metrics, mad_threshold, details),
                ],
            )
    # A calibration written processing_failed: the window stands, the run fails. Raised once,
    # by the pass that wrote that row (a row already stored by another pass raises nothing).
    if calibration_error is not None and reference_written:
        raise FailureWritten(written) from calibration_error
    if digit_error is not None and digit_written:
        raise FailureWritten(written) from digit_error
    return written


def _pending_performance(conn) -> list:
    """Data passes without a performance pass, oldest first."""
    p, q = t.monitoring_passes, t.monitoring_passes.alias("performance")
    done = sa.select(q.c.window_end).where(
        q.c.kind == PERFORMANCE, q.c.window_end == p.c.window_end
    )
    return conn.execute(
        sa.select(p).where(p.c.kind == DATA, ~sa.exists(done)).order_by(p.c.window_end)
    ).all()


def performance_pass(engine: Engine, prepared, now: datetime) -> bool:
    """Write the ``performance`` metrics of a prepared window, once, from its data-pass entries.

    The performance pass of an ``unavailable`` data pass is ``unavailable`` too
    (``data_pass_unavailable``): there are no prepared entries to measure. Any other permanent
    error is written as ``unavailable`` with ``processing_failed`` and then raised as
    ``FailureWritten``; a transient one propagates.
    """
    window = Window(to_utc(prepared.window_start), to_utc(prepared.window_end), prepared.n_entries)
    if prepared.status == UNAVAILABLE:
        return _unavailable_performance_pass(engine, window, prepared, "data_pass_unavailable", now)
    try:
        return _measure_performance(engine, window, prepared, now)
    except Exception as exc:
        if _is_transient(exc):
            raise
        logger.exception(
            "performance pass of window %s failed permanently; written unavailable", window.end
        )
        written = _unavailable_performance_pass(engine, window, prepared, PROCESSING_FAILED, now)
        raise FailureWritten(written) from exc


def _unavailable_performance_pass(engine, window: Window, prepared, reason: str, now) -> bool:
    details = {"model_version": prepared.model_version, "reason": reason}
    with engine.begin() as conn:
        if not _insert_pass(
            conn,
            window,
            PERFORMANCE,
            prepared.model_version,
            UNAVAILABLE,
            0,
            now,
            {"reason": reason},
        ):
            return False
        conn.execute(
            t.monitoring_metrics.insert(),
            [
                _metric(window, PERFORMANCE, metric, None, UNAVAILABLE, details)
                for metric in ("labelled_entries", "label_coverage", "topk_hit_rate")
            ],
        )
    return True


def _measure_performance(engine: Engine, window: Window, prepared, now: datetime) -> bool:
    """The body of ``performance_pass`` for a data pass that has prepared entries."""
    r, g = t.monitoring_window_rows, t.ground_truth
    released = sa.select(g.c.posting_id, g.c.label).where(g.c.released_at <= now).subquery()
    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(r.c.posting_id, r.c.score, released.c.label)
            .outerjoin(released, released.c.posting_id == r.c.posting_id)
            .where(r.c.window_end == window.end)
            .order_by(r.c.posting_id)
        ).all()
    entries = pd.DataFrame([tuple(x) for x in rows], columns=["posting_id", "score", "label"])
    entries["label"] = entries["label"].astype("Int64")
    m = compute_performance_metrics(WindowData(window, entries))
    status = m.perf_status

    with engine.begin() as conn:
        if not _insert_pass(
            conn, window, PERFORMANCE, prepared.model_version, status, len(entries), now
        ):
            return False
        labelled = entries[entries["label"].notna()]
        if len(labelled):
            conn.execute(
                t.monitoring_window_labels.insert(),
                [
                    {"window_end": window.end, "posting_id": pid, "label": int(label)}
                    for pid, label in zip(labelled["posting_id"], labelled["label"])
                ],
            )
        details = {"model_version": prepared.model_version}
        conn.execute(
            t.monitoring_metrics.insert(),
            [
                _metric(
                    window, PERFORMANCE, "labelled_entries", m.labelled_entries, status, details
                ),
                _metric(window, PERFORMANCE, "label_coverage", m.label_coverage, status, details),
                _metric(
                    window,
                    PERFORMANCE,
                    "topk_hit_rate",
                    m.topk_hit_rate,
                    status,
                    {**details, "k": m.k},
                ),
            ],
        )
    return True


def _cached(load: Callable[[str], object]) -> Callable[[str], object]:
    """``load`` memoized per version for one run, failures included (one load per version)."""
    done: dict[str, object] = {}

    def get(version: str):
        if version not in done:
            try:
                done[version] = load(version)
            except Unavailable as exc:
                done[version] = exc
        value = done[version]
        if isinstance(value, Unavailable):
            raise value
        return value

    return get


# --- retraining: submission, reconciliation, decision ---------------------------------------

# Prefect flow-run states after which the run does nothing more (StateType values).
TERMINAL_FLOW_RUN_STATES = frozenset({"COMPLETED", "FAILED", "CRASHED", "CANCELLED"})


def training_idempotency_key(claimed: ClaimedEvent) -> str:
    """The Prefect idempotency key of one submission: the event id, its ``claimed_at`` (the id
    alone restarts at 1 when the jerisk database is reset while Prefect keeps its runs) and the
    attempt (a resubmission after a transient worker failure is a new run)."""
    return f"retraining-event-{claimed.id}-{claim_stamp(claimed.claimed_at)}-{claimed.attempt}"


def submit_training_deployment(claimed: ClaimedEvent) -> str:
    """Start the ``training`` deployment for one attempt of an event, without waiting; the
    flow run id.

    ``timeout=0`` returns as soon as the flow run is created: a 15-30 minute training run must
    never hold the monitoring slot (``jerisk.flows_runner``). ``as_subflow=False`` keeps the
    training run independent of this monitoring run, so cancelling one never cancels the other.
    The idempotency key (``training_idempotency_key``) makes the server return the existing
    run when the same attempt is submitted again (Prefect 3.9.6:
    ``create_flow_run_from_deployment`` with ``idempotency_key``), so a submission whose reply
    was lost can be repeated safely. Parameters are JSON: ``claimed_at`` is an ISO string.
    """
    flow_run = run_deployment(
        f"{training_flow.name}/{TRAINING_DEPLOYMENT}",
        parameters={
            "retraining_event_id": claimed.id,
            "claimed_at": to_utc(claimed.claimed_at).isoformat(),
            "attempt": claimed.attempt,
        },
        timeout=0,
        as_subflow=False,
        idempotency_key=training_idempotency_key(claimed),
    )
    return str(flow_run.id)


def read_flow_run_state(flow_run_id: str) -> str | None:
    """The Prefect state type of a flow run (``"RUNNING"``, ``"COMPLETED"``, ...); None when
    the server does not know the run (``ObjectNotFound``, a 404: its database was reset)."""
    from uuid import UUID

    from prefect import get_client

    with get_client(sync_client=True) as client:
        try:
            run = client.read_flow_run(UUID(flow_run_id))
        except ObjectNotFound:
            return None
    if run.state is None:
        return "PENDING"
    if run.state.is_failed() and run.state.name in ("training_failed", "no_released_labels"):
        return run.state.name
    return run.state.type.value


@dataclass(frozen=True)
class RegistryOutcome:
    run_id: str
    version: str
    promoted: bool


class _PromotionPending(Exception):
    """The candidate is visible while the promotion writer still owns the lock."""


def find_event_version(event_id: int, claimed_at: datetime) -> RegistryOutcome | None:
    """The registered ``je-risk`` version tagged with this event and ``claimed_at``
    (``EVENT_TAG``, ``CLAIMED_AT_TAG``, set at registration), or None.

    ``promoted`` is the version's ``promoted`` tag; when registration stopped before that tag
    was written, whether the ``production`` alias points to the version.
    """
    client = mlflow.MlflowClient()
    found = client.search_model_versions(
        f"name = '{REGISTERED_MODEL}' and tags.{EVENT_TAG} = '{event_id}' "
        f"and tags.{CLAIMED_AT_TAG} = '{claim_stamp(claimed_at)}'"
    )
    if not found:
        return None
    version = max(found, key=lambda v: int(v.version))
    if "promoted" in version.tags:
        promoted = version.tags["promoted"] == "true"
    else:
        # The first read can observe creation before the writer updates the alias.
        try:
            with promotion_lock(blocking=False):
                tags = client.get_model_version(REGISTERED_MODEL, version.version).tags
                if "promoted" in tags:
                    promoted = tags["promoted"] == "true"
                else:
                    aliases = client.get_registered_model(REGISTERED_MODEL).aliases
                    promoted = str(aliases.get(PRODUCTION_ALIAS)) == str(version.version)
        except BlockingIOError as exc:
            raise _PromotionPending from exc
    return RegistryOutcome(version.run_id, str(version.version), promoted)


def _http_status(exc: BaseException) -> int | None:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code
    return None


def submission_outcome(exc: BaseException) -> str:
    """Classify a submission error by type and HTTP status, never by message.

    - ``"refused"``: definitive. The deployment is missing (``ObjectNotFound``, which Prefect
      raises for a 404 on the deployment) or the server answered 4xx other than 408 or 429.
    - ``"transient"``: the server may have accepted the run or may accept it later. A
      network error, timeout, remote protocol interruption, a 5xx, 408 or
      429 answer, or any error ``_is_transient`` already classifies as transient.
    - All other submission errors are definitive, including local protocol and TLS failures.
    """
    if _tls_failure(exc) is not None:
        return "refused"
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(
            current, (ObjectNotFound, httpx.UnsupportedProtocol, httpx.LocalProtocolError)
        ):
            return "refused"
        status = _http_status(current)
        if status is not None:
            return "transient" if _is_retry_status(status) else "refused"
        if isinstance(
            current, (httpx.NetworkError, httpx.TimeoutException, httpx.RemoteProtocolError)
        ):
            return "transient"
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return "transient" if _is_transient(exc) else "refused"


def _is_dependency_transient(exc: BaseException) -> bool:
    """A transient error of the database, MLflow or Prefect (``_is_transient`` plus the
    Prefect client's transport errors and retry statuses)."""
    return submission_outcome(exc) == "transient"


def write_retrying_once(engine: Engine, write: Callable[[sa.Connection], bool]) -> bool:
    """``write(conn)`` in its own transaction, tried a second time after a transient error."""
    for attempt in (1, 2):
        try:
            with engine.begin() as conn:
                return write(conn)
        except Exception as exc:
            if attempt == 2 or not _is_transient(exc):
                raise
            logger.warning("retraining event write failed, retrying once", exc_info=True)
    raise AssertionError("unreachable")


def _flow_run_terminal(state: str | None) -> bool:
    return state is None or state in TERMINAL_FLOW_RUN_STATES


def _reconcile_isolated(
    engine: Engine,
    e,
    settle: Callable[[], None],
    *,
    code: str,
    clock,
    errors: list,
    last_reasons: tuple[str, ...] | None = None,
) -> None:
    """``settle()`` for one event, so that one event's error never stops the others.

    A transient error (``_is_dependency_transient``) leaves the event for the next run. Any
    other error marks the event ``failed`` with ``code``, the literal its caller writes
    (``reconciliation_failed``, or ``registry_lookup_failed`` for the late registry lookup),
    conditional on the state and attempt read (and ``last_reasons``, when given), logs the
    error type, and is appended to ``errors``, so the run ends Failed once. A later run no
    longer selects the event for that step, so the same error fails one run only.
    """
    try:
        settle()
    except _PromotionPending:
        return  # Another monitoring pass reads the finalized version.
    except Exception as exc:
        if _is_dependency_transient(exc):
            logger.warning(
                "retraining event %d: reconciliation failed transiently, retried next run",
                e.id,
                exc_info=True,
            )
            return
        logger.error(
            "retraining event %d: reconciliation failed permanently (%s); marking it failed (%s)",
            e.id,
            type(exc).__name__,
            code,
            exc_info=exc,
        )
        errors.append(exc)
        try:
            write_retrying_once(
                engine,
                lambda conn: mark_failed(
                    conn,
                    e.id,
                    code,
                    states=(e.state,),
                    attempt=e.attempt,
                    last_reasons=last_reasons,
                    clock=clock,
                ),
            )
        except Exception:
            logger.exception("retraining event %d could not be marked failed (%s)", e.id, code)


def _settle_training(
    engine: Engine,
    e,
    *,
    clock,
    read_state: Callable[[str], str | None],
    find_version: Callable[[int, datetime], RegistryOutcome | None],
    errors: list,
) -> None:
    """``reconcile_training`` for one ``submitted`` or ``training`` event."""
    with engine.connect() as conn:
        expired = is_expired(conn, expiry_anchor(e), clock)
    if not expired and e.flow_run_id is not None:
        if e.state_read_error is not None:
            return
        try:
            state = read_state(e.flow_run_id)
        except Exception as exc:
            if _is_dependency_transient(exc):
                raise  # left for the next run by _reconcile_isolated
            # The error concerns Prefect, not the event, whose worker may be alive: the event
            # is left, and its attempt's expiry bounds how long.
            if not write_retrying_once(engine, lambda conn: record_state_read_failure(conn, e)):
                return
            logger.error(
                "retraining event %d: flow run %s state unreadable (%s); left %s until its "
                "attempt expires",
                e.id,
                e.flow_run_id,
                type(exc).__name__,
                e.state,
                exc_info=exc,
            )
            errors.append(exc)
            return
        if state in ("training_failed", "no_released_labels"):
            write_retrying_once(
                engine,
                lambda conn: mark_failed(
                    conn, e.id, state, states=(e.state,), attempt=e.attempt, clock=clock
                ),
            )
            return
        if not _flow_run_terminal(state):
            return
    found = find_version(e.id, to_utc(e.claimed_at))
    if found is not None:
        done = write_retrying_once(
            engine,
            lambda conn: record_registry_outcome(
                conn,
                e.id,
                state=e.state,
                attempt=e.attempt,
                run_id=found.run_id,
                new_version=found.version,
                promoted=found.promoted,
                clock=clock,
            ),
        )
        logger.info("retraining event %d recorded trained from the registry: %s", e.id, done)
        return
    # The worker never passed its final check before registration (``registering_at``
    # empty), so nothing was registered and the attempt can be run again.
    restartable = e.registering_at is None
    if expired:
        code = "claim_expired"
    elif restartable and e.attempt < MAX_ATTEMPTS:
        done = write_retrying_once(
            engine, lambda conn: resubmit(conn, e.id, e.state, e.attempt, clock=clock)
        )
        if done:
            logger.info("retraining event %d: attempt %d resubmitted", e.id, e.attempt + 1)
        else:
            logger.warning(
                "retraining event %d: attempt %d not resubmitted (the event changed since it "
                "was read); settled again next run",
                e.id,
                e.attempt + 1,
            )
        return
    elif restartable:
        code = "retries_exhausted"
    else:
        code = "training_lost"
    write_retrying_once(
        engine,
        lambda conn: mark_failed(
            conn, e.id, code, states=(e.state,), attempt=e.attempt, clock=clock
        ),
    )
    logger.warning("retraining event %d failed: %s", e.id, code)


def _settle_expired_registration(
    engine: Engine,
    e,
    *,
    clock,
    find_version: Callable[[int, datetime], RegistryOutcome | None],
) -> None:
    """``reconcile_training`` for one ``failed`` event with an MLflow run and a last reason in
    ``LATE_LOOKUP_REASONS``."""
    found = find_version(e.id, to_utc(e.claimed_at))
    if found is None:
        return
    done = write_retrying_once(
        engine,
        lambda conn: record_registry_outcome(
            conn,
            e.id,
            state=FAILED,
            attempt=e.attempt,
            run_id=found.run_id,
            new_version=found.version,
            promoted=found.promoted,
            last_reasons=LATE_LOOKUP_REASONS,
            clock=clock,
        ),
    )
    logger.warning(
        "retraining event %d registered version %s after it was marked failed (%s); "
        "recorded trained: %s",
        e.id,
        found.version,
        e.reasons[-1],
        done,
    )


def reconcile_training(
    engine: Engine,
    *,
    clock,
    read_state: Callable[[str], str | None],
    find_version: Callable[[int, datetime], RegistryOutcome | None],
    errors: list,
) -> None:
    """Settle ``submitted`` and ``training`` events whose flow run ended, or whose current
    attempt expired, without the event being finished; then look again for versions
    registered after an expiry.

    For each such event, MLflow is searched for a version tagged with the event
    (``find_version``):

    - found: the event is ``trained`` from that version (``run_id``, ``new_version``,
      ``promoted``), whatever happened to the worker's own final write;
    - else, an expired attempt: ``failed`` with ``claim_expired``;
    - else, the worker never passed its final check before registration (``registering_at``
      null: ``submitted``, released by the worker after a transient failure or never started;
      ``training``, the worker stopped before registering, its release lost): resubmitted with
      the next attempt (``resubmit``), or ``failed`` with ``retries_exhausted`` after
      ``MAX_ATTEMPTS``;
    - else (``training`` past the final check, the run ended): ``failed`` with
      ``training_lost``.

    A permanent error reading a non-expired attempt's flow run state concerns Prefect, not the
    event: it is logged and appended to ``errors`` once, and the event is left (its attempt's
    expiry bounds this). A transient one leaves the event for the next run.

    Then every ``failed`` event whose last reason is in ``LATE_LOOKUP_REASONS``
    (``claim_expired``, ``training_lost``, ``reconciliation_failed``) and that recorded an
    MLflow run, failed within ``EXPIRED_LOOKUP_PERIOD`` (``expired_registrations``), is looked
    up again: its worker may have registered after the failure was recorded. A version found
    moves it ``failed`` -> ``trained`` (``record_registry_outcome``, conditional on that state,
    attempt and last reasons). A permanent error in that lookup closes the event with
    ``registry_lookup_failed``, which is not in the set, so it is not looked up again.

    A running or queued flow run is left alone. Every update is conditional on the state and
    attempt read here, so a worker that moves the event meanwhile wins. Each event is settled
    on its own (``_reconcile_isolated``).
    """
    with engine.connect() as conn:
        pending = [e for e in active_events(conn) if e.state in (SUBMITTED, TRAINING)]
        late = expired_registrations(conn, clock)
    for e in pending:
        _reconcile_isolated(
            engine,
            e,
            lambda e=e: _settle_training(
                engine,
                e,
                clock=clock,
                read_state=read_state,
                find_version=find_version,
                errors=errors,
            ),
            code="reconciliation_failed",
            clock=clock,
            errors=errors,
        )
    for e in late:
        _reconcile_isolated(
            engine,
            e,
            lambda e=e: _settle_expired_registration(
                engine, e, clock=clock, find_version=find_version
            ),
            code="registry_lookup_failed",
            clock=clock,
            errors=errors,
            last_reasons=LATE_LOOKUP_REASONS,
        )


def _submit_claimed(engine: Engine, e, submit: Callable[[ClaimedEvent], str], *, clock, errors):
    """``reconcile_submissions`` for one ``claimed`` event."""
    event = ClaimedEvent(e.id, to_utc(e.claimed_at), e.attempt)
    with engine.connect() as conn:
        expired = is_expired(conn, expiry_anchor(e), clock)
    code = "claim_expired" if expired else None
    if code is None:
        try:
            flow_run_id = submit(event)
        except Exception as exc:
            outcome = submission_outcome(exc)
            if outcome == "transient":
                logger.warning(
                    "retraining: submitting event %d failed transiently; it stays claimed "
                    "and is submitted again next run",
                    e.id,
                    exc_info=True,
                )
                return
            logger.exception("retraining: the training deployment refused event %d", e.id)
            code = "submit_failed"
        else:
            write_retrying_once(
                engine,
                lambda conn: mark_submitted(
                    conn, event.id, event.attempt, flow_run_id, clock=clock
                ),
            )
            logger.info(
                "retraining: event %d attempt %d submitted as flow run %s",
                e.id,
                e.attempt,
                flow_run_id,
            )
            return
    try:
        write_retrying_once(
            engine,
            lambda conn: mark_failed(conn, event.id, code, attempt=event.attempt, clock=clock),
        )
    except Exception as exc:
        logger.exception(
            "retraining: event %d could not be marked failed (%s); it stays claimed, so no "
            "window is claimed until it expires (%s after its attempt began)",
            e.id,
            code,
            CLAIM_EXPIRY,
        )
        if not _is_transient(exc):
            errors.append(exc)


def reconcile_submissions(
    engine: Engine, submit: Callable[[ClaimedEvent], str], *, clock, errors: list
) -> None:
    """Submit every ``claimed`` event (a new claim, a claim whose reply or submission was
    lost, or a resubmitted attempt) with its current idempotency key; Prefect returns the
    existing run for a repeated key, so a repeated submission never starts a second run.

    - accepted: ``submitted`` with the flow run and ``submitted_at``;
    - definitively refused (``submission_outcome``): ``failed`` with ``submit_failed``;
    - transient: left ``claimed`` and logged; the next run submits again.

    An event whose current attempt expired is not submitted: it is ``failed`` with
    ``claim_expired``. If a ``failed`` mark cannot be written, the event stays ``claimed``: a
    transient error is logged, any other is appended to ``errors``. Any other error escaping
    one event (recording ``submitted``, for example) is handled by ``_reconcile_isolated``:
    left for the next run when transient, else ``failed`` with ``reconciliation_failed``; the
    other events are still submitted.
    """
    with engine.connect() as conn:
        claimed = [e for e in active_events(conn) if e.state == CLAIMED]
    for e in claimed:
        _reconcile_isolated(
            engine,
            e,
            lambda e=e: _submit_claimed(engine, e, submit, clock=clock, errors=errors),
            code="reconciliation_failed",
            clock=clock,
            errors=errors,
        )


def _decide_and_claim(engine: Engine, *, clock, errors: list) -> int | None:
    """``decide_and_claim``; the event id claimed, if any.

    A permanent decision failure is recorded once in ``retraining_decision_errors``
    (``decision_failed``, for the window being judged, or without a window) and appended to
    ``errors``; later decisions skip that window. A transient failure records nothing and is
    logged: the next run decides again. A failure of the claim itself is logged when transient
    (the claim may have committed; reconciliation submits it) and appended otherwise.
    """
    try:
        with engine.connect() as conn:
            decision, claimed = decide_and_claim(conn, clock=clock)
    except RetrainDecisionFailed as failure:
        cause = failure.__cause__ or failure
        window_end, code = failure.window_end, failure.code
        if _is_dependency_transient(failure):
            logger.warning("retraining decision failed, decided again next run", exc_info=True)
            return None
        logger.error("retraining decision failed for window %s", failure.window_end, exc_info=cause)
        try:
            write_retrying_once(
                engine,
                lambda conn: record_decision_error(
                    conn,
                    window_end,
                    code,
                    {"error_type": type(cause).__name__},
                    clock=clock,
                ),
            )
        except Exception:
            logger.exception("retraining decision error could not be recorded")
        errors.append(cause)
        return None
    except Exception as exc:
        if _is_dependency_transient(exc):
            logger.warning("retraining claim failed, reconciled next run", exc_info=True)
        else:
            logger.exception("retraining claim failed unexpectedly")
            errors.append(exc)
        return None
    if not decision.trigger:
        logger.info("retraining: not triggered (%s)", ", ".join(decision.reasons))
        return None
    if claimed is None:
        logger.info("retraining: window %s not claimed (taken or cooldown)", decision.window_end)
        return None
    logger.info("retraining: window %s claimed as event %d", decision.window_end, claimed.id)
    return claimed.id


def retraining_step(
    engine: Engine,
    submit_training: Callable[[ClaimedEvent], str],
    *,
    clock=None,
    read_flow_run_state: Callable[[str], str | None] = read_flow_run_state,
    find_event_version: Callable[[int, datetime], RegistryOutcome | None] = find_event_version,
) -> int | None:
    """Apply the retraining rule; the event id claimed by this run, if any.

    In order: training reconciliation (``reconcile_training``), the decision and claim
    (``decide_and_claim``, under the lock, at the claim's clock: the database clock, or
    ``clock()`` in tests), then submission reconciliation (``reconcile_submissions``), which
    also submits a new claim. Transient errors are logged and left for the next run; the first
    other error is raised once all three steps have run, so the run ends Failed.
    """
    errors: list[Exception] = []
    try:
        reconcile_training(
            engine,
            clock=clock,
            read_state=read_flow_run_state,
            find_version=find_event_version,
            errors=errors,
        )
    except Exception as exc:
        if _is_dependency_transient(exc):
            logger.warning("retraining reconciliation failed, retried next run", exc_info=True)
        else:
            logger.exception("retraining reconciliation failed unexpectedly")
            errors.append(exc)
    claimed = _decide_and_claim(engine, clock=clock, errors=errors)
    try:
        reconcile_submissions(engine, submit_training, clock=clock, errors=errors)
    except Exception as exc:
        if _is_dependency_transient(exc):
            logger.warning("retraining submission failed, retried next run", exc_info=True)
        else:
            logger.exception("retraining submission failed unexpectedly")
            errors.append(exc)
    if errors:
        raise errors[0]
    return claimed


def run_monitoring_once(
    engine: Engine,
    now: datetime | None = None,
    *,
    load_model: Callable[[str], RiskModel] = load_scoring_model,
    load_bundle: Callable[[str], ReferenceBundle] = load_version_bundle,
    load_holdout: Callable[[str], pd.DataFrame] = load_calibration_holdout,
    size_minutes: int = WINDOW_MINUTES,
    label_delay_sec: int | None = None,
    submit_training: Callable[[ClaimedEvent], str] = submit_training_deployment,
    retraining_clock: Callable[[], datetime] | None = None,
    read_flow_run_state: Callable[[str], str | None] = read_flow_run_state,
    find_event_version: Callable[[int, datetime], RegistryOutcome | None] = find_event_version,
) -> MonitoringRun:
    """One monitoring pass over the database at ``engine`` (see the module docstring).

    Failures are told apart by type, code and status, never by message. Only a transient
    failure (``_is_transient``: the database unreachable or a transient SQLSTATE, the MLflow
    server, the artifact store or the ledger host unreachable or cut off mid-body, a TLS
    disconnect, an HTTP 408/429/5xx answer, the registry's included (``_registry_read``), or a
    temporary MLflow error code) stops that loop, writes nothing and returns, so the next run
    retries the same window. Every other failure is permanent: the pass writes it as
    ``unavailable``, with the literal code of an ``Unavailable`` (a dependency refusal
    included: ``model_missing``, ``registry_denied``, ``registry_unusable``, ``tls_untrusted``,
    ``tls_failed``) or as
    ``processing_failed`` (logged with its traceback), and the cursor moves on. A permanent
    error raised before the window's scoring version is known is written the same way under
    ``UNKNOWN_MODEL_VERSION`` (``window_load_failed``). Bad-input codes leave
    the run Completed. A ``processing_failed`` or ``window_load_failed`` pass points at an
    error in this code: every window is still written and the cursor still moves, but the
    first such error is raised after both loops so the Prefect run ends Failed; those passes
    are not retried by the next run. An exception that escapes a pass anyway (only while
    writing the ``unavailable`` pass itself) stops that loop and writes nothing, so that
    window stays pending and is retried; the performance loop still runs, and the exception is
    raised at the end too.

    After both loops the retraining rule runs (``retraining_step``): it reconciles the events
    in progress with Prefect (``read_flow_run_state``) and MLflow (``find_event_version``),
    decides and claims at the claim's own clock (the database clock; ``retraining_clock`` in
    tests), and submits claimed events (``submit_training`` starts the training deployment).
    The rule's transient errors are logged and left for the next run; its first other error is
    raised at the end like the others.
    """
    now = datetime.now(UTC) if now is None else to_utc(now)
    delay = _label_delay_sec() if label_delay_sec is None else label_delay_sec
    model_of, bundle_of, holdout_of = (
        _cached(load_model),
        _cached(load_bundle),
        _cached(load_holdout),
    )
    unexpected: list[Exception] = []

    def attempt(step: Callable[[], bool], what: str, end: datetime) -> bool | None:
        """``step()``; None when it failed and the loop must stop."""
        try:
            return step()
        except FailureWritten as failure:
            # Written unavailable and counted; the error fails the run after both loops.
            unexpected.append(failure.__cause__)
            return failure.written
        except Exception as exc:
            if _is_transient(exc):
                logger.warning(
                    "%s of window %s failed, retrying next run", what, end, exc_info=True
                )
            else:
                logger.exception("%s of window %s failed unexpectedly", what, end)
                unexpected.append(exc)
        return None

    result = MonitoringRun()
    with engine.connect() as conn:
        last = conn.execute(
            sa.select(sa.func.max(t.monitoring_passes.c.window_end)).where(
                t.monitoring_passes.c.kind == DATA
            )
        ).scalar()
        since = None if last is None else to_utc(last)
        windows = tumbling_windows(conn, size_minutes, now, since)
    for window in windows:
        done = attempt(
            lambda w=window: data_pass(engine, w, now, model_of, bundle_of, holdout_of),
            "data pass",
            window.end,
        )
        if done is None:
            break
        if done:
            result.data_passes.append(window.end)

    with engine.connect() as conn:
        pending = _pending_performance(conn)
    for prepared in pending:
        window = Window(
            to_utc(prepared.window_start), to_utc(prepared.window_end), prepared.n_entries
        )
        if not performance_ready(window, now, delay):
            continue
        done = attempt(
            lambda p=prepared: performance_pass(engine, p, now), "performance pass", window.end
        )
        if done is None:
            break
        if done:
            result.performance_passes.append(window.end)
    try:
        result.retraining_event = retraining_step(
            engine,
            submit_training,
            clock=retraining_clock,
            read_flow_run_state=read_flow_run_state,
            find_event_version=find_event_version,
        )
    except Exception as exc:
        # retraining_step logs and absorbs transient errors and raises the first other one.
        logger.exception("retraining rule failed unexpectedly")
        unexpected.append(exc)
    logger.info(
        "monitoring: %d data pass(es), %d performance pass(es)",
        len(result.data_passes),
        len(result.performance_passes),
    )
    if unexpected:
        raise unexpected[0]
    return result


@flow(name="monitoring_flow")
def monitoring_flow() -> MonitoringRun:
    """One monitoring run against ``JERISK_DATABASE_URL`` and the MLflow registry."""
    engine = sa.create_engine(os.environ["JERISK_DATABASE_URL"], pool_pre_ping=True)
    try:
        return run_monitoring_once(engine)
    finally:
        engine.dispose()
        # Peak resident memory of this flow-run process (Linux reports kibibytes).
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f"monitoring_flow peak RSS {peak / 1024:.0f} MiB", flush=True)
