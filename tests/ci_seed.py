"""One-shot seed of the CI integration stack (``docker-compose.ci.yml``, service ``seed``).

Fits the tiny fixture model and registers it through ``register_and_promote``, the production
path (provenance tags, reference bundle, bundled code and ``code_digest`` tag), so the API
serves ``je-risk`` version 1 behind alias ``production``. Does nothing when the alias already
exists, so the stack can be started twice.
"""

from pathlib import Path

import mlflow

from jerisk.data.download import load_ledger
from jerisk.data.split import holdout_split, split_by_year
from jerisk.registry import (
    PRODUCTION_ALIAS,
    REGISTERED_MODEL,
    build_reference_bundle,
    packaged_hit_rate,
    register_and_promote,
)
from jerisk.training.risk_model import fit_risk_model

FIXTURE = Path(__file__).parent / "fixtures" / "ledger_sample.csv"


def production_exists(client: mlflow.MlflowClient) -> bool:
    if not client.search_registered_models(f"name = '{REGISTERED_MODEL}'"):
        return False
    return PRODUCTION_ALIAS in client.get_registered_model(REGISTERED_MODEL).aliases


def main() -> None:
    client = mlflow.MlflowClient()
    if production_exists(client):
        print(f"{REGISTERED_MODEL}@{PRODUCTION_ALIAS} already exists; nothing to seed")
        return
    train, holdout, holdout_hash = holdout_split(split_by_year(load_ledger(FIXTURE))[0])
    model = fit_risk_model(train, "lgbm", "RT", {"n_estimators": 50}, seed=42)
    bundle = build_reference_bundle(train, holdout, model)
    mlflow.set_experiment("ci-seed")
    with mlflow.start_run(run_name="ci_seed_lgbm_RT") as run:
        mlflow.set_tags({"holdout_hash": holdout_hash, "leaky": "false"})
        mlflow.log_params({"family": "lgbm", "tiers": "RT"})
        mlflow.log_metric(
            "holdout_topk_hit_rate", packaged_hit_rate(model.predict(None, holdout), holdout)
        )
    version, promoted, reason = register_and_promote(
        run.info.run_id, model, bundle, holdout, random_rate=0.0
    )
    if not promoted:
        raise SystemExit(f"seed version {version} was not promoted: {reason}")
    print(f"{REGISTERED_MODEL} v{version} promoted ({reason})")


if __name__ == "__main__":
    main()
