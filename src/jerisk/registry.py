"""Model registry: packaging a selected run, its reference bundle, and the promotion gate.

Registered model ``je-risk``; the version that serves is the one behind alias ``production``.
Each registered version's run carries an artifact directory ``reference_bundle/`` that
monitoring reads through ``load_reference_bundle_at`` only.
"""

import contextlib
import fcntl
import hashlib
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.metadata import version as installed_version
from pathlib import Path
from typing import NamedTuple

import mlflow
import numpy as np
import pandas as pd
from mlflow.store.artifact.artifact_repository_registry import get_artifact_repository

import jerisk
from jerisk.data.split import entry_ids_hash, holdout_split
from jerisk.evaluation.topk import production_k, topk_hit_rate
from jerisk.features.build import build_entry_features, entry_amounts, entry_labels
from jerisk.features.digits import calibrate_mad_threshold, clean_entry_amounts, first_digit_profile
from jerisk.training.risk_model import RiskModel

REGISTERED_MODEL = "je-risk"
PRODUCTION_ALIAS = "production"
MODEL_NAME = "model"
BUNDLE_DIR = "reference_bundle"
PRODUCTION_K_FRACTION = 0.01  # the budget of ``jerisk.evaluation.topk.production_k``
GATE_METRIC = "holdout_topk_hit_rate"
DIGITS = list(range(1, 10))
PACKAGE_DIR = Path(jerisk.__file__).resolve().parent

# Runtime requirements of the pickled model. ``jerisk`` is not on PyPI and is not listed: its
# source is bundled with the model through ``code_paths`` (see ``register_and_promote``).
_RUNTIME_PACKAGES = ("mlflow", "numpy", "pandas", "scikit-learn", "lightgbm", "pyarrow")


@dataclass(frozen=True)
class ReferenceBundle:
    """Reference data frozen with a registered version, for monitoring."""

    reference_features: pd.DataFrame  # training-part features of the served tiers
    digit_profile: np.ndarray  # first-digit shares of training entry amounts, digits 1..9
    mad_threshold: float  # first-digit MAD alarm threshold
    production_k_fraction: float  # review budget as a fraction of the population


def calibration_half(holdout_lines: pd.DataFrame) -> pd.DataFrame:
    """Calibration half of the frozen holdout: ``holdout_split(holdout, frac=0.5, seed=42)``'s
    first part. The MAD threshold and the monitoring drift-share threshold calibrate on its
    label-0 entries (``clean_entry_amounts``)."""
    calibration, _acceptance, _ = holdout_split(holdout_lines, frac=0.5, seed=42)
    return calibration


def build_reference_bundle(
    train_lines: pd.DataFrame, holdout_lines: pd.DataFrame, model: RiskModel
) -> ReferenceBundle:
    """Reference bundle of a model fitted on ``train_lines``.

    The MAD threshold is calibrated on the clean (label 0) entry amounts of the calibration half
    of the holdout, as the digit tests do: ``holdout_split(holdout, frac=0.5, seed=42)``, whose
    first part is the calibration half.
    """
    profile = first_digit_profile(entry_amounts(train_lines))
    threshold = calibrate_mad_threshold(
        clean_entry_amounts(calibration_half(holdout_lines)), profile
    )
    features = build_entry_features(train_lines, model.reference, set(model.tiers))
    return ReferenceBundle(features, profile, float(threshold), PRODUCTION_K_FRACTION)


def _write_bundle(bundle: ReferenceBundle, directory: Path) -> None:
    bundle.reference_features.to_parquet(directory / "reference_features.parquet")
    files = {
        "digit_profile.json": {"digits": DIGITS, "profile": bundle.digit_profile},
        "mad_threshold.json": {"mad_threshold": bundle.mad_threshold},
        "production_k_fraction.json": {"production_k_fraction": bundle.production_k_fraction},
    }
    for name, payload in files.items():
        payload = {k: np.asarray(v).tolist() for k, v in payload.items()}
        (directory / name).write_text(json.dumps(payload, indent=2) + "\n")


def _json_number(value, what: str) -> float:
    """``value`` as a float when it is a finite JSON number; never a boolean, a string or null
    (``float()`` would read ``true`` as 1.0 and ``"0.012"`` as 0.012)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{what}: expected a JSON number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{what}: an integer beyond float range") from exc
    if not math.isfinite(number):  # json.loads accepts the NaN and Infinity tokens
        raise ValueError(f"{what}: expected a finite number, got {number}")
    return number


def _json_object(payload, name: str) -> dict:
    # A JSON root that is not an object (a list, null, ...) is a wrong type; load_version_bundle
    # records every permanent decoding error alike as bundle_invalid.
    if not isinstance(payload, dict):
        raise TypeError(f"{name}: expected a JSON object, got {type(payload).__name__}")
    return payload


def parse_digit_profile(payload: dict) -> np.ndarray:
    """The nine first-digit shares of a ``digit_profile.json`` payload: nine finite JSON numbers,
    none negative, summing to one (as ``jerisk.features.digits`` requires of a reference)."""
    payload = _json_object(payload, "digit_profile.json")
    if payload.get("digits") != DIGITS:
        raise ValueError(
            f"digit_profile.json: expected digits {DIGITS}, got {payload.get('digits')}"
        )
    shares = payload.get("profile")
    if not isinstance(shares, list) or len(shares) != 9:
        raise ValueError("digit_profile.json: expected a list of 9 digit shares")
    profile = np.asarray([_json_number(v, "digit_profile.json share") for v in shares])
    if (profile < 0).any() or not np.isclose(profile.sum(), 1):
        raise ValueError("digit_profile.json: expected 9 nonnegative digit shares summing to one")
    return profile


def parse_mad_threshold(payload: dict) -> float:
    """The first-digit MAD threshold of a ``mad_threshold.json`` payload, in [0, 1]: a mean
    absolute difference of shares is never negative and never above 1."""
    value = _json_number(
        _json_object(payload, "mad_threshold.json").get("mad_threshold"), "mad_threshold"
    )
    if not 0 <= value <= 1:
        raise ValueError(f"mad_threshold: expected a value in [0, 1], got {value}")
    return value


def parse_production_k_fraction(payload: dict) -> float:
    """The review budget of a ``production_k_fraction.json`` payload, in (0, 1]."""
    value = _json_number(
        _json_object(payload, "production_k_fraction.json").get("production_k_fraction"),
        "production_k_fraction",
    )
    if not 0 < value <= 1:
        raise ValueError(f"production_k_fraction: expected a value in (0, 1], got {value}")
    return value


class ArtifactTransferError(Exception):
    """The file transfers that failed during one artifact download, each with its own type.

    ``ArtifactRepository.download_artifacts`` runs the transfers in a thread pool and replaces
    their errors with one ``MlflowException`` that has neither cause nor context, and whose
    error code is ``INTERNAL_ERROR`` unless every failure shares one other code: a connection
    error then looks like any internal error. ``errors`` keeps the originals so that callers can
    classify them by type; the aggregate is this exception's ``__cause__``.
    """

    def __init__(self, errors: list[BaseException]):
        super().__init__(f"{len(errors)} artifact file transfer(s) failed")
        self.errors = list(errors)


def download_keeping_transfer_errors(repo, artifact_path: str, dst_path: str) -> str:
    """``repo.download_artifacts(artifact_path, dst_path)``, raising ``ArtifactTransferError``
    when file transfers failed.

    The transfer boundary is the repository's ``_download_file``. A repository that delegates
    to another one (``models:/``, ``runs:/``) is followed down to the one that transfers. Its
    ``_download_file`` is wrapped on that instance only, for the duration of this call.
    """
    target = repo
    while getattr(target, "repo", None) is not None:
        target = target.repo
    own = vars(target).get("_download_file")
    transfer = target._download_file
    errors: list[BaseException] = []

    def recorded(remote_file_path, local_path):
        try:
            return transfer(remote_file_path, local_path)
        except Exception as exc:
            errors.append(exc)  # list.append is atomic: transfers run in a thread pool
            raise

    target._download_file = recorded
    try:
        return repo.download_artifacts(artifact_path, dst_path)
    except Exception as exc:
        if errors:
            raise ArtifactTransferError(errors) from exc
        raise
    finally:
        if own is None:
            del target._download_file
        else:
            target._download_file = own


def load_reference_bundle(version: str) -> ReferenceBundle:
    """Reference bundle of registered version ``version`` of ``je-risk``."""
    client = mlflow.MlflowClient()
    run_id = client.get_model_version(REGISTERED_MODEL, version).run_id
    return load_reference_bundle_at(client.get_run(run_id).info.artifact_uri)


def load_reference_bundle_at(run_artifact_uri: str) -> ReferenceBundle:
    """Reference bundle stored under the run artifact URI ``run_artifact_uri``; no registry
    read (monitoring makes those itself, to classify their failures)."""
    repo = get_artifact_repository(run_artifact_uri)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(download_keeping_transfer_errors(repo, BUNDLE_DIR, tmp))

        def read(name: str):
            return json.loads((root / name).read_text())

        return ReferenceBundle(
            reference_features=pd.read_parquet(root / "reference_features.parquet"),
            digit_profile=parse_digit_profile(read("digit_profile.json")),
            mad_threshold=parse_mad_threshold(read("mad_threshold.json")),
            production_k_fraction=parse_production_k_fraction(read("production_k_fraction.json")),
        )


def promote_if_better(candidate_metric: float, current_metric: float) -> bool:
    """A candidate replaces production when its holdout top-K hit rate is at least as high."""
    return candidate_metric >= current_metric


class PromotionDecision(NamedTuple):
    promoted: bool
    code: str  # stable identifier, written literally below; never derived from ``reason``
    reason: str  # human-readable explanation


HOLDOUT_STATUSES = ("same", "mismatch", "unverified")


def promotion_decision(
    candidate_metric: float,
    current_metric: float | None,
    random_rate: float,
    holdout_status: str = "same",
) -> PromotionDecision:
    """Promotion decision, its code and its reason.

    Without a production version (``current_metric is None``) the candidate is the first version
    of record and is always promoted, flagged when it does not beat the random baseline (a hit
    rate equal to random does not beat it). Otherwise the two hit rates are compared only when
    both versions are known to be scored on the same frozen holdout (``holdout_status="same"``);
    a different holdout (``"mismatch"``) or a production run without a holdout identity
    (``"unverified"``) is never promoted.

    The frozen holdout is reused here by the gate: it already gave the final report of every run
    in Task 4a, and promotion decisions are reported separately from the independent evaluation.
    """
    if holdout_status not in HOLDOUT_STATUSES:
        raise ValueError(f"unknown holdout status {holdout_status!r}")
    if current_metric is None:
        if candidate_metric > random_rate:
            return PromotionDecision(True, "first_version", "first version")
        return PromotionDecision(True, "first_version_below_random", "first version; below random")
    if holdout_status == "mismatch":
        return PromotionDecision(False, "holdout_mismatch", "holdout mismatch")
    if holdout_status == "unverified":
        return PromotionDecision(
            False, "holdout_unverified", "production run has no holdout identity"
        )
    if promote_if_better(candidate_metric, current_metric):
        reason = f"candidate {candidate_metric:.4f} >= production {current_metric:.4f}"
        return PromotionDecision(True, "not_worse", reason)
    reason = f"candidate {candidate_metric:.4f} < production {current_metric:.4f}"
    return PromotionDecision(False, "worse", reason)


def check_packaged_parity(family: str, packaged_metric: float, logged_metric: float) -> None:
    """Refuse a LightGBM package whose holdout hit rate differs from its run's logged value.

    The isolation forest is exempt: clipping its scaled scores to [0, 1] can tie entries at the
    top-K boundary, so its packaged value may legitimately differ. The gate itself always uses
    the packaged value.
    """
    if family == "lgbm" and not np.isclose(packaged_metric, logged_metric, rtol=0, atol=1e-12):
        raise ValueError(
            f"packaged model parity failed: holdout hit rate {packaged_metric} "
            f"differs from the run's logged {logged_metric}"
        )


def packaged_hit_rate(scored: pd.DataFrame, holdout_lines: pd.DataFrame) -> float:
    """Top-K hit rate of served scores (a ``predict`` output) on the holdout, ties shared."""
    scores = scored.set_index("posting_id")["score"]
    labels = entry_labels(holdout_lines).loc[scores.index]
    return topk_hit_rate(scores, labels, production_k(len(labels)))


# Run in a fresh interpreter that has not imported ``jerisk``: MLflow puts the version's bundled
# ``code/`` first on ``sys.path`` while loading, so the version scores with its own feature code.
_SCORE_VERSION = """
import sys
import mlflow
import pandas as pd
model = mlflow.pyfunc.load_model(sys.argv[1])
import jerisk
pd.read_parquet(sys.argv[2]).pipe(model.predict).to_parquet(sys.argv[3])
print(jerisk.__file__)
"""


def score_version_in_fresh_process(version: str, lines: pd.DataFrame) -> pd.DataFrame:
    """``predict`` output of registered ``version`` on ``lines``, run with its bundled code."""
    with tempfile.TemporaryDirectory() as tmp:
        source, target = Path(tmp) / "lines.parquet", Path(tmp) / "scores.parquet"
        lines.to_parquet(source)
        uri = f"models:/{REGISTERED_MODEL}/{version}"
        result = subprocess.run(
            # -I: no current directory on sys.path and no PYTHON* variables, so only the
            # installed environment and the version's bundled code are importable.
            [sys.executable, "-I", "-c", _SCORE_VERSION, uri, str(source), str(target)],
            check=False,
            capture_output=True,
            text=True,
            timeout=900,
        )
        if result.returncode != 0:
            raise RuntimeError(f"scoring version {version} failed:\n{result.stderr[-4000:]}")
        jerisk_file = result.stdout.strip().splitlines()[-1]
        if f"{os.sep}code{os.sep}jerisk{os.sep}" not in jerisk_file:
            raise RuntimeError(f"version {version} did not score with its bundled code")
        return pd.read_parquet(target)


def _production_version(client: mlflow.MlflowClient) -> str | None:
    """Version behind alias ``production``, or None before the first version of record."""
    if not client.search_registered_models(f"name = '{REGISTERED_MODEL}'"):
        return None
    current = client.get_registered_model(REGISTERED_MODEL).aliases.get(PRODUCTION_ALIAS)
    return None if current is None else str(current)


def _lock_path(registry_uri: str) -> Path:
    """Lock file shared by every promotion into the registry at ``registry_uri`` on this host.

    The default directory sits in the system temp directory, which other users can share, so it
    is created private (mode 0700) and refused unless it is a real directory owned by this user.
    """
    default = Path(tempfile.gettempdir()) / f"jerisk-locks-{os.getuid()}"
    directory = Path(os.environ.get("JERISK_LOCK_DIR") or default)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError(
            f"lock directory {directory} must be a private directory of this user"
        )
    key = hashlib.sha256(f"{registry_uri}\n{REGISTERED_MODEL}".encode()).hexdigest()[:16]
    return directory / f"promotion-{key}.lock"


@contextlib.contextmanager
def promotion_lock(blocking: bool = True) -> Iterator[None]:
    """Hold the exclusive promotion lock for the current registry (``fcntl.flock``, POSIX only).

    Every write of the ``production`` alias in this package happens inside this lock, so two
    promotions through ``register_and_promote`` cannot interleave between reading the alias and
    setting it. The lock is local to one host: it does not serialize writers on other machines,
    or code that sets the alias through MLflow directly. With ``blocking=False`` a held lock
    raises ``BlockingIOError`` instead of waiting.
    """
    fd = os.open(
        _lock_path(mlflow.get_registry_uri()), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600
    )
    with os.fdopen(fd, "r+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def git_commit(directory: Path = PACKAGE_DIR) -> str:
    """``git rev-parse HEAD`` in ``directory``, or "unknown" outside a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=directory,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def code_digest(directory: Path = PACKAGE_DIR) -> str:
    """SHA-256 over the source files of a ``jerisk`` tree, sorted by relative path.

    Compiled caches (``__pycache__``, ``*.pyc``) are skipped, so the live package and the copy
    bundled with a model give the same digest when their sources are identical.
    """
    digest = hashlib.sha256()
    files = sorted(
        p
        for p in Path(directory).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    )
    for path in files:
        digest.update(path.relative_to(directory).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def _check_provenance(run, model: RiskModel, holdout_lines: pd.DataFrame) -> str:
    """Refuse a run whose metadata does not vouch for this package; return its holdout hash."""
    tags, params = run.data.tags, run.data.params
    holdout_hash = tags.get("holdout_hash", "")
    if not holdout_hash:
        raise ValueError(f"run {run.info.run_id}: missing or empty holdout_hash tag")
    if tags.get("leaky") != "false":
        raise ValueError(f"run {run.info.run_id}: leaky tag is {tags.get('leaky')!r}, not 'false'")
    for key, packaged in (("family", model.family), ("tiers", model.tiers)):
        if params.get(key) != packaged:
            raise ValueError(
                f"run {run.info.run_id}: {key} {params.get(key)!r} does not match the "
                f"packaged model's {packaged!r}"
            )
    supplied = entry_ids_hash(holdout_lines["posting_id"])
    if supplied != holdout_hash:
        raise ValueError(
            f"run {run.info.run_id}: the holdout passed (hash {supplied[:12]}...) is not the run's "
            f"holdout (hash {holdout_hash[:12]}...)"
        )
    return holdout_hash


def register_and_promote(
    run_id: str,
    model: RiskModel,
    bundle: ReferenceBundle,
    holdout_lines: pd.DataFrame,
    random_rate: float,
    version_tags: dict[str, str] | None = None,
) -> tuple[str, bool, str]:
    """Log ``model`` and ``bundle`` on run ``run_id``, register it, and apply the gate.

    ``version_tags`` are set on the model version when it is created (``register_model``), so
    a version is never visible without them (Task 9b: the retraining event it belongs to). They
    play no part in the gate.

    Provenance: registration is refused (``ValueError``, nothing logged or registered) unless the
    run carries a nonempty ``holdout_hash`` tag equal to the identity of ``holdout_lines``, a
    ``leaky`` tag of "false", and ``family``/``tiers`` params that match the package. A run that
    already holds a packaged model is refused too, so a version's bundle is never overwritten.

    Gate: the candidate and the current production version are both scored as served (their
    packaged models) on the same identified holdout, and their top-K hit rates are compared. The
    production version is scored in a fresh process so it uses its own bundled code. A
    production run whose holdout identity differs or is missing is never compared. The Task 4a
    metric is kept as the tag ``task4a_holdout_topk_hit_rate``; for LightGBM the packaged value
    must equal it.

    Concurrency: MLflow has no compare-and-set on aliases, so everything from reading the current
    production version to setting the alias runs inside ``promotion_lock``; a second promotion
    through this function waits for the first and is then gated against whatever it promoted.
    The lock is host-local: writers on other hosts, or code that sets the alias through MLflow
    directly, are not serialized by it. For those, the alias is re-read just before it is set; if
    it no longer points to the version that was compared, the candidate is not promoted (code
    ``alias_changed``), which narrows but cannot close that outside race. A deployment with
    several hosts must keep one promoting writer (for example a Prefect concurrency limit of 1).

    Code: the model is logged with ``code_paths`` holding a copy of the ``jerisk`` source, and
    the run is tagged ``git_commit`` (checkout HEAD, which ignores uncommitted changes and can be
    "unknown") and ``code_digest`` (SHA-256 of the bundled source files, see ``code_digest``).
    MLflow only prepends that copy to ``sys.path`` at load time; a process that already imported
    ``jerisk`` keeps its own copy. Serving must therefore either load each bundle in a fresh
    process or verify that ``code_digest`` of the code it actually runs equals the tag. Third-
    party libraries are pinned only through ``pip_requirements``, and Python is not pinned.

    Returns ``(version, promoted, reason)``; the decision's code and reason are tagged
    ``promotion_code`` and ``promotion_reason`` on the run and on the model version.
    """
    client = mlflow.MlflowClient()
    if client.list_artifacts(run_id, BUNDLE_DIR) or client.list_artifacts(run_id, MODEL_NAME):
        raise ValueError(f"run {run_id} already holds a packaged model; register a run only once")
    candidate_run = client.get_run(run_id)
    holdout_hash = _check_provenance(candidate_run, model, holdout_lines)
    task4a_metric = candidate_run.data.metrics[GATE_METRIC]
    candidate_metric = packaged_hit_rate(model.predict(None, holdout_lines), holdout_lines)
    check_packaged_parity(model.family, candidate_metric, task4a_metric)

    with promotion_lock():
        gate_tags = {
            "task4a_holdout_topk_hit_rate": repr(task4a_metric),
            "gate_candidate_hit_rate": repr(candidate_metric),
        }
        current = _production_version(client)
        current_metric, holdout_status = None, "same"
        if current is not None:
            current_run = client.get_run(client.get_model_version(REGISTERED_MODEL, current).run_id)
            current_hash = current_run.data.tags.get("holdout_hash", "")
            if not current_hash:
                holdout_status = "unverified"
            elif current_hash != holdout_hash:
                holdout_status = "mismatch"
            gate_tags["gate_production_version"] = current
            current_metric = float(
                "nan"
            )  # not compared unless both holdouts are identified as equal
            if holdout_status == "same":
                scored = score_version_in_fresh_process(current, holdout_lines)
                current_metric = packaged_hit_rate(scored, holdout_lines)
                gate_tags["gate_production_hit_rate"] = repr(current_metric)
        decision = promotion_decision(candidate_metric, current_metric, random_rate, holdout_status)

        requirements = [f"{p}=={installed_version(p)}" for p in _RUNTIME_PACKAGES]
        with mlflow.start_run(run_id=run_id):
            mlflow.set_tags(
                {"git_commit": git_commit(), "code_digest": code_digest(PACKAGE_DIR), **gate_tags}
            )
            info = mlflow.pyfunc.log_model(
                name=MODEL_NAME,
                python_model=model,
                pip_requirements=requirements,
                code_paths=[str(PACKAGE_DIR)],
            )
            with tempfile.TemporaryDirectory() as tmp:
                _write_bundle(bundle, Path(tmp))
                mlflow.log_artifacts(tmp, artifact_path=BUNDLE_DIR)
            mlflow.log_metric("packaged_holdout_topk_hit_rate", candidate_metric)

        version = str(
            mlflow.register_model(info.model_uri, REGISTERED_MODEL, tags=version_tags).version
        )
        if decision.promoted:
            now = _production_version(client)
            if now != current:
                decision = PromotionDecision(
                    False,
                    "alias_changed",
                    f"production alias moved from version {current} to {now} during registration",
                )
            else:
                if current is not None:
                    previous = client.get_model_version(REGISTERED_MODEL, current)
                    if "promoted" not in previous.tags:
                        # Preserve evidence if its worker died after moving the alias.
                        client.set_model_version_tag(REGISTERED_MODEL, current, "promoted", "true")
                client.set_registered_model_alias(REGISTERED_MODEL, PRODUCTION_ALIAS, version)
        client.set_model_version_tag(
            REGISTERED_MODEL, version, "promoted", str(decision.promoted).lower()
        )
    tags = {
        "promoted": str(decision.promoted).lower(),
        "promotion_code": decision.code,
        "promotion_reason": decision.reason,
    }
    for key, value in tags.items():
        client.set_tag(run_id, key, value)
        if key != "promoted":
            client.set_model_version_tag(REGISTERED_MODEL, version, key, value)
    return version, decision.promoted, decision.reason
