"""The model the API serves, refreshed from the MLflow registry on a timer.

``ModelHolder`` resolves alias ``production`` of ``je-risk`` to a version when it starts and
then every ``refresh_seconds``. When the version changed, it loads the immutable
``models:/je-risk/<version>`` and swaps ``(model, version, run_id)`` together under a lock, so a
request never sees a model with another version's number. When resolving, checking or loading
fails, it keeps serving the previous model (or stays not ready when there is none), increments
``api_model_refresh_failures_total`` and logs the reason. Transient failures are retried. A code
identity or interface refusal is permanent for that version and tag, so it is counted and logged
once while the alias stays there.

Code identity (serving note from Task 4b): each registered version bundles the ``jerisk``
source it was trained with (``code_paths``) and its run carries a ``code_digest`` tag, the
SHA-256 of that source (``jerisk.registry.code_digest``). The API itself lives in ``jerisk``,
so ``jerisk`` is always imported before a model loads and MLflow's bundled copy never applies:
the model would run the API's own feature code. Before a version is swapped in, its run's
``code_digest`` tag is therefore compared with the digest of the code this process runs
(``code_digest(PACKAGE_DIR)``). A missing tag or a different digest refuses that version: it
is a refresh failure like any other, and the previous model keeps serving. A refusal is
counted and logged once: while the alias still points to the refused version with the same tag,
later ticks skip it silently. A new alias value, or a changed tag on that version, is evaluated
again. After a load, the alias is read again: when it moved meanwhile (for example a
rollback during the download) the loaded candidate is discarded, which is not a failure, and
the next tick resolves the alias anew. Load failures are not remembered: they may be transient and are retried, and counted,
on every tick.
"""

import logging
import threading
from typing import Any, NamedTuple

import mlflow
from prometheus_client import CollectorRegistry, Counter

from jerisk.registry import PACKAGE_DIR, PRODUCTION_ALIAS, REGISTERED_MODEL, code_digest

logger = logging.getLogger(__name__)


class ServedModel(NamedTuple):
    model: Any  # mlflow.pyfunc.PyFuncModel
    version: str
    run_id: str  # the MLflow run that holds this version (a version's run never changes)


class CodeMismatchError(RuntimeError):
    """A registered version was built from other ``jerisk`` code than the running one."""


class ModelInterfaceError(RuntimeError):
    """A registered version permanently lacks the interactive scoring interface."""


class ModelHolder:
    def __init__(self, refresh_seconds: int = 60, registry: CollectorRegistry | None = None):
        if refresh_seconds <= 0:
            raise ValueError(f"refresh_seconds must be positive, got {refresh_seconds}")
        self.refresh_seconds = refresh_seconds
        self.running_digest = code_digest(PACKAGE_DIR)
        self.refresh_failures = Counter(
            "api_model_refresh_failures",
            "Model refreshes that failed to resolve, check or load a version.",
            registry=registry,
        )
        self._served: ServedModel | None = None
        # Last refused (version, code_digest tag): while the alias stays on it, it is skipped.
        self._refused: tuple[str, str | None] | None = None
        self._lock = threading.Lock()
        self._refresh_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def current(self) -> ServedModel | None:
        """The served ``(model, version, run_id)``, or None before the first successful load."""
        with self._lock:
            return self._served

    @property
    def version(self) -> str | None:
        served = self.current()
        return None if served is None else served.version

    def start(self) -> None:
        """Refresh now and then every ``refresh_seconds``, in a background thread."""
        if self._thread is not None:
            raise RuntimeError("ModelHolder already started")
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="model-refresh", daemon=True)
        self._thread.start()

    def stop(self, timeout: float | None = 30) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def _run(self) -> None:
        while not self._stop.is_set():
            self.refresh()
            self._stop.wait(self.refresh_seconds)

    def refresh(self) -> bool:
        """One refresh. True when the served version is the production one afterwards."""
        with self._refresh_lock:
            try:
                return self._refresh()
            except Exception:  # any failure keeps the previous model serving
                self.refresh_failures.inc()
                logger.warning(
                    "model refresh failed; still serving version %s", self.version, exc_info=True
                )
                return False

    def _refresh(self) -> bool:
        client = mlflow.MlflowClient()
        version = str(client.get_model_version_by_alias(REGISTERED_MODEL, PRODUCTION_ALIAS).version)
        if version == self.version:
            return True
        run_id = client.get_model_version(REGISTERED_MODEL, version).run_id
        tag = client.get_run(run_id).data.tags.get("code_digest") if run_id else None
        if self._refused == (version, tag):
            return False  # same permanent refusal as last tick: already counted and logged
        if tag != self.running_digest:
            self._refused = (version, tag)
            raise CodeMismatchError(
                f"version {version} was built from jerisk code with digest {tag!r}, "
                f"but this API runs {self.running_digest!r}; refusing to serve it"
            )
        model = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL}/{version}")
        package = model.unwrap_python_model()
        if not all(
            callable(getattr(package, name, None))
            for name in ("score_with_features", "explain_features")
        ):
            self._refused = (version, tag)
            raise ModelInterfaceError(f"version {version} lacks the interactive scoring interface")
        now = str(client.get_model_version_by_alias(REGISTERED_MODEL, PRODUCTION_ALIAS).version)
        if now != version:  # production moved while the files downloaded (e.g. a rollback)
            logger.info(
                "discarding version %s: production moved to %s during loading", version, now
            )
            return False
        with self._lock:
            self._served = ServedModel(model, version, run_id)
        self._refused = None
        logger.info("now serving %s version %s", REGISTERED_MODEL, version)
        return True
