"""Ensure a production model exists and smoke-test its immutable version."""

from pathlib import Path

import mlflow
from prefect.deployments import run_deployment

from jerisk.data.download import load_ledger
from jerisk.data.schema import TRAINING_COLUMNS
from jerisk.flows_runner import DEPLOYMENT
from jerisk.registry import PRODUCTION_ALIAS, REGISTERED_MODEL, _production_version, code_digest
from jerisk.training.flow import training_flow


def main() -> None:
    client = mlflow.MlflowClient()
    digest = code_digest()
    number = _production_version(client)
    version = client.get_model_version(REGISTERED_MODEL, number) if number is not None else None
    if version is None:
        reason = "training: production alias missing"
    elif client.get_run(version.run_id).data.tags.get("code_digest") != digest:
        reason = "retraining: production code differed"
    else:
        reason = None

    if reason is not None:
        print(reason, flush=True)
        run = run_deployment(f"{training_flow.name}/{DEPLOYMENT}")
        if run.state is None or not run.state.is_completed():
            raise RuntimeError(f"Training did not complete: {run.id} ({run.state})")
        version = client.get_model_version_by_alias(REGISTERED_MODEL, PRODUCTION_ALIAS)
        if client.get_run(version.run_id).data.tags.get("code_digest") != digest:
            raise RuntimeError("Production model code still differs after training")

    model = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL}/{version.version}")
    lines = load_ledger(Path("tests/fixtures/ledger_sample.csv"))
    ids = lines["posting_id"].drop_duplicates().head(3)
    sample = lines.loc[lines["posting_id"].isin(ids), list(TRAINING_COLUMNS)]
    scores = model.predict(sample)
    if (
        len(scores) != 3
        or set(scores["posting_id"]) != set(ids)
        or not scores["score"].between(0, 1).all()
    ):
        raise RuntimeError("Expected one finite score in [0, 1] for each of three fixture entries")
    status = "promoted" if reason is not None else "already in production"
    print(f"{REGISTERED_MODEL} v{version.version} {status}; smoke score ok", flush=True)


if __name__ == "__main__":
    main()
