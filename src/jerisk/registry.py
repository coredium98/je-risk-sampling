"""Model registry: packaging a selected run, its reference bundle, and the promotion gate.

Registered model ``je-risk``; the version that serves is the one behind alias ``production``.
Each registered version's run carries an artifact directory ``reference_bundle/`` that
monitoring reads through ``load_reference_bundle`` only.
"""

import json
import subprocess
import tempfile
from dataclasses import dataclass
from importlib.metadata import version as installed_version
from pathlib import Path
from typing import NamedTuple

import mlflow
import numpy as np
import pandas as pd

import jerisk
from jerisk.data.split import holdout_split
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


def build_reference_bundle(
    train_lines: pd.DataFrame, holdout_lines: pd.DataFrame, model: RiskModel
) -> ReferenceBundle:
    """Reference bundle of a model fitted on ``train_lines``.

    The MAD threshold is calibrated on the clean (label 0) entry amounts of the calibration half
    of the holdout, as the digit tests do: ``holdout_split(holdout, frac=0.5, seed=42)``, whose
    first part is the calibration half.
    """
    profile = first_digit_profile(entry_amounts(train_lines))
    calibration, _acceptance, _ = holdout_split(holdout_lines, frac=0.5, seed=42)
    threshold = calibrate_mad_threshold(clean_entry_amounts(calibration), profile)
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


def parse_digit_profile(payload: dict) -> np.ndarray:
    """The nine first-digit shares of a ``digit_profile.json`` payload, layout checked."""
    if payload.get("digits") != DIGITS:
        raise ValueError(
            f"digit_profile.json: expected digits {DIGITS}, got {payload.get('digits')}"
        )
    profile = np.asarray(payload.get("profile"), dtype=float)
    if profile.shape != (9,):
        raise ValueError(f"digit_profile.json: expected 9 digit shares, got shape {profile.shape}")
    return profile


def load_reference_bundle(version: str) -> ReferenceBundle:
    """Reference bundle of registered version ``version`` of ``je-risk``."""
    run_id = mlflow.MlflowClient().get_model_version(REGISTERED_MODEL, version).run_id
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(
            mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path=BUNDLE_DIR, dst_path=tmp
            )
        )

        def read(name: str, key: str | None = None):
            payload = json.loads((root / name).read_text())
            return payload if key is None else payload[key]

        return ReferenceBundle(
            reference_features=pd.read_parquet(root / "reference_features.parquet"),
            digit_profile=parse_digit_profile(read("digit_profile.json")),
            mad_threshold=float(read("mad_threshold.json", "mad_threshold")),
            production_k_fraction=float(
                read("production_k_fraction.json", "production_k_fraction")
            ),
        )


def promote_if_better(candidate_metric: float, current_metric: float) -> bool:
    """A candidate replaces production when its holdout top-K hit rate is at least as high."""
    return candidate_metric >= current_metric


class PromotionDecision(NamedTuple):
    promoted: bool
    code: str  # stable identifier, written literally below; never derived from ``reason``
    reason: str  # human-readable explanation


def promotion_decision(
    candidate_metric: float,
    current_metric: float | None,
    random_rate: float,
    same_holdout: bool = True,
) -> PromotionDecision:
    """Promotion decision, its code and its reason.

    Without a production version (``current_metric is None``) the candidate is the first version
    of record and is always promoted, flagged when it does not beat the random baseline (a hit
    rate equal to random does not beat it). Otherwise the two hit rates are compared only when
    both runs were scored on the same frozen holdout (equal ``holdout_hash`` tags); if not, the
    candidate is not promoted.

    The frozen holdout is reused here by the gate: it already gave the final report of every run
    in Task 4a, and promotion decisions are reported separately from the independent evaluation.
    """
    if current_metric is None:
        if candidate_metric > random_rate:
            return PromotionDecision(True, "first_version", "first version")
        return PromotionDecision(True, "first_version_below_random", "first version; below random")
    if not same_holdout:
        return PromotionDecision(False, "holdout_mismatch", "holdout mismatch")
    if promote_if_better(candidate_metric, current_metric):
        reason = f"candidate {candidate_metric:.4f} >= production {current_metric:.4f}"
        return PromotionDecision(True, "not_worse", reason)
    reason = f"candidate {candidate_metric:.4f} < production {current_metric:.4f}"
    return PromotionDecision(False, "worse", reason)


def check_packaged_parity(family: str, packaged_metric: float, logged_metric: float) -> None:
    """Refuse a LightGBM package whose holdout hit rate differs from its run's logged value.

    The isolation forest is exempt: clipping its scaled scores to [0, 1] can tie entries at the
    top-K boundary, so its packaged value may legitimately differ.
    """
    if family == "lgbm" and not np.isclose(packaged_metric, logged_metric, rtol=0, atol=1e-12):
        raise ValueError(
            f"packaged model parity failed: holdout hit rate {packaged_metric} "
            f"differs from the run's logged {logged_metric}"
        )


def _holdout_hit_rate(model: RiskModel, holdout_lines: pd.DataFrame) -> float:
    out = model.predict(None, holdout_lines).set_index("posting_id")["score"]
    labels = entry_labels(holdout_lines).loc[out.index]
    return topk_hit_rate(out, labels, production_k(len(labels)))


def _production_version(client: mlflow.MlflowClient) -> str | None:
    """Version behind alias ``production``, or None before the first version of record."""
    if not client.search_registered_models(f"name = '{REGISTERED_MODEL}'"):
        return None
    return client.get_registered_model(REGISTERED_MODEL).aliases.get(PRODUCTION_ALIAS)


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


def register_and_promote(
    run_id: str,
    model: RiskModel,
    bundle: ReferenceBundle,
    holdout_lines: pd.DataFrame,
    random_rate: float,
) -> tuple[str, bool, str]:
    """Log ``model`` and ``bundle`` on run ``run_id``, register it, and apply the gate.

    The gate compares ``holdout_topk_hit_rate`` as logged on the candidate's run and on the
    current production version's run, and only when both runs carry the same ``holdout_hash``.
    Returns ``(version, promoted, reason)``; the decision, its code and its reason are logged as
    run tags and model version tags. A run that already holds a packaged model is refused, so
    each version's reference bundle on its run can never be overwritten by a later registration.
    For LightGBM, the packaged model must reproduce the run's logged holdout hit rate.

    Train/serve code skew: the model is logged with ``code_paths`` holding a copy of the
    ``jerisk`` package as it is at logging time (uncommitted changes included), and MLflow puts
    that copy first on ``sys.path`` when the model is loaded, so scoring uses the feature code
    the model was trained with. The run is tagged ``git_commit`` with the checkout's HEAD.
    This does not pin third-party libraries beyond ``pip_requirements`` nor the Python version;
    the SHA does not reflect uncommitted changes; and a process that already imported another
    ``jerisk`` before loading the model may keep using it.
    """
    client = mlflow.MlflowClient()
    if client.list_artifacts(run_id, BUNDLE_DIR) or client.list_artifacts(run_id, MODEL_NAME):
        raise ValueError(f"run {run_id} already holds a packaged model; register a run only once")
    candidate_run = client.get_run(run_id).data
    candidate_metric = candidate_run.metrics[GATE_METRIC]
    current_metric, same_holdout = None, True
    current = _production_version(client)
    if current is not None:
        current_run = client.get_run(client.get_model_version(REGISTERED_MODEL, current).run_id)
        current_metric = current_run.data.metrics[GATE_METRIC]
        same_holdout = candidate_run.tags.get("holdout_hash") == current_run.data.tags.get(
            "holdout_hash"
        )
    decision = promotion_decision(candidate_metric, current_metric, random_rate, same_holdout)
    packaged_metric = _holdout_hit_rate(model, holdout_lines)
    check_packaged_parity(model.family, packaged_metric, candidate_metric)

    requirements = [f"{p}=={installed_version(p)}" for p in _RUNTIME_PACKAGES]
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("git_commit", git_commit())
        info = mlflow.pyfunc.log_model(
            name=MODEL_NAME,
            python_model=model,
            pip_requirements=requirements,
            code_paths=[str(PACKAGE_DIR)],
        )
        with tempfile.TemporaryDirectory() as tmp:
            _write_bundle(bundle, Path(tmp))
            mlflow.log_artifacts(tmp, artifact_path=BUNDLE_DIR)
        mlflow.log_metric("packaged_holdout_topk_hit_rate", packaged_metric)

    version = mlflow.register_model(info.model_uri, REGISTERED_MODEL).version
    if decision.promoted:
        client.set_registered_model_alias(REGISTERED_MODEL, PRODUCTION_ALIAS, version)
    tags = {
        "promoted": str(decision.promoted).lower(),
        "promotion_code": decision.code,
        "promotion_reason": decision.reason,
    }
    for key, value in tags.items():
        client.set_tag(run_id, key, value)
        client.set_model_version_tag(REGISTERED_MODEL, version, key, value)
    return str(version), decision.promoted, decision.reason
