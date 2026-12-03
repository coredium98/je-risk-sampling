"""Model registry: packaging a selected run, its reference bundle, and the promotion gate.

Registered model ``je-risk``; the version that serves is the one behind alias ``production``.
Each registered version's run carries an artifact directory ``reference_bundle/`` that
monitoring reads through ``load_reference_bundle`` only.
"""

import json
import tempfile
from dataclasses import dataclass
from importlib.metadata import version as installed_version
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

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

# Runtime requirements of the pickled model. ``jerisk`` itself must be importable where the
# model is loaded (the serving image installs it); it is not on PyPI, so it is not listed.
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
        "digit_profile.json": {"digits": list(range(1, 10)), "profile": bundle.digit_profile},
        "mad_threshold.json": {"mad_threshold": bundle.mad_threshold},
        "production_k_fraction.json": {"production_k_fraction": bundle.production_k_fraction},
    }
    for name, payload in files.items():
        payload = {k: np.asarray(v).tolist() for k, v in payload.items()}
        (directory / name).write_text(json.dumps(payload, indent=2) + "\n")


def load_reference_bundle(version: str) -> ReferenceBundle:
    """Reference bundle of registered version ``version`` of ``je-risk``."""
    run_id = mlflow.MlflowClient().get_model_version(REGISTERED_MODEL, version).run_id
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(
            mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path=BUNDLE_DIR, dst_path=tmp
            )
        )

        def read(name: str, key: str):
            return json.loads((root / name).read_text())[key]

        return ReferenceBundle(
            reference_features=pd.read_parquet(root / "reference_features.parquet"),
            digit_profile=np.asarray(read("digit_profile.json", "profile"), dtype=float),
            mad_threshold=float(read("mad_threshold.json", "mad_threshold")),
            production_k_fraction=float(
                read("production_k_fraction.json", "production_k_fraction")
            ),
        )


def promote_if_better(candidate_metric: float, current_metric: float) -> bool:
    """A candidate replaces production when its holdout top-K hit rate is at least as high."""
    return candidate_metric >= current_metric


def promotion_decision(
    candidate_metric: float, current_metric: float | None, random_rate: float
) -> tuple[bool, str]:
    """Promotion decision and its reason.

    Without a production version (``current_metric is None``) the candidate is the first version
    of record and is always promoted, flagged when it does not beat the random baseline.

    The frozen holdout is reused here by the gate: it already gave the final report of every run
    in Task 4a, and promotion decisions are reported separately from the independent evaluation.
    """
    if current_metric is None:
        if candidate_metric > random_rate:
            return True, "first version"
        return True, "first version; below random"
    promoted = promote_if_better(candidate_metric, current_metric)
    sign = ">=" if promoted else "<"
    return promoted, f"candidate {candidate_metric:.4f} {sign} production {current_metric:.4f}"


def _holdout_hit_rate(model: RiskModel, holdout_lines: pd.DataFrame) -> float:
    out = model.predict(None, holdout_lines).set_index("posting_id")["score"]
    labels = entry_labels(holdout_lines).loc[out.index]
    return topk_hit_rate(out, labels, production_k(len(labels)))


def _production_version(client: mlflow.MlflowClient) -> str | None:
    """Version behind alias ``production``, or None before the first version of record."""
    if not client.search_registered_models(f"name = '{REGISTERED_MODEL}'"):
        return None
    return client.get_registered_model(REGISTERED_MODEL).aliases.get(PRODUCTION_ALIAS)


def register_and_promote(
    run_id: str,
    model: RiskModel,
    bundle: ReferenceBundle,
    holdout_lines: pd.DataFrame,
    random_rate: float,
) -> tuple[str, bool, str]:
    """Log ``model`` and ``bundle`` on run ``run_id``, register it, and apply the gate.

    The gate compares ``holdout_topk_hit_rate`` as logged on the candidate's run and on the
    current production version's run. Returns ``(version, promoted, reason)``; the reason and
    decision are logged as run tags and model version tags.
    """
    client = mlflow.MlflowClient()
    requirements = [f"{p}=={installed_version(p)}" for p in _RUNTIME_PACKAGES]
    with mlflow.start_run(run_id=run_id):
        info = mlflow.pyfunc.log_model(
            name=MODEL_NAME, python_model=model, pip_requirements=requirements
        )
        with tempfile.TemporaryDirectory() as tmp:
            _write_bundle(bundle, Path(tmp))
            mlflow.log_artifacts(tmp, artifact_path=BUNDLE_DIR)
        mlflow.log_metric("packaged_holdout_topk_hit_rate", _holdout_hit_rate(model, holdout_lines))

    current = _production_version(client)
    version = mlflow.register_model(info.model_uri, REGISTERED_MODEL).version
    candidate_metric = client.get_run(run_id).data.metrics[GATE_METRIC]
    current_metric = None
    if current is not None:
        current_run = client.get_model_version(REGISTERED_MODEL, current).run_id
        current_metric = client.get_run(current_run).data.metrics[GATE_METRIC]
    promoted, reason = promotion_decision(candidate_metric, current_metric, random_rate)
    if promoted:
        client.set_registered_model_alias(REGISTERED_MODEL, PRODUCTION_ALIAS, version)
    tags = {"promoted": str(promoted).lower(), "promotion_reason": reason}
    for key, value in tags.items():
        client.set_tag(run_id, key, value)
        client.set_model_version_tag(REGISTERED_MODEL, version, key, value)
    return str(version), promoted, reason
