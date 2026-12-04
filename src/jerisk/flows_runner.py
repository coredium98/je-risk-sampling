"""Serve the training deployment in this container's process runner."""

import os

from prefect import serve
from prefect.types.entrypoint import EntrypointType

from jerisk.training.flow import training_flow

DEPLOYMENT = "training"


def main() -> None:
    deployment = training_flow.to_deployment(
        name=DEPLOYMENT,
        entrypoint_type=EntrypointType.MODULE_PATH,
        parameters={"n_trials": int(os.environ.get("TRAINING_TRIALS", "20"))},
    )
    serve(deployment, limit=1)


if __name__ == "__main__":
    main()
