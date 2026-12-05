"""Serve the training and monitoring deployments in this container's process runner.

Training runs one at a time (deployment concurrency limit 1; extra runs wait in
``AwaitingConcurrencySlot``). Monitoring runs every 2 minutes in its own lane, also one at a
time, so it never waits behind a 15-30 minute training run; a monitoring run that comes due
while the previous one is still running is cancelled (``CANCEL_NEW``) instead of queued. The runner itself has no overall
limit: the two deployment limits bound it to one training and one monitoring run.
"""

import os
from datetime import timedelta

from prefect import serve
from prefect.client.schemas.objects import ConcurrencyLimitConfig, ConcurrencyLimitStrategy
from prefect.deployments.runner import RunnerDeployment
from prefect.types.entrypoint import EntrypointType

from jerisk.deployment_names import TRAINING_DEPLOYMENT
from jerisk.monitoring.flow import monitoring_flow
from jerisk.training.flow import training_flow

DEPLOYMENT = TRAINING_DEPLOYMENT
MONITORING_DEPLOYMENT = "monitoring"
MONITORING_INTERVAL = timedelta(minutes=2)


def deployments() -> list[RunnerDeployment]:
    training = training_flow.to_deployment(
        name=DEPLOYMENT,
        entrypoint_type=EntrypointType.MODULE_PATH,
        parameters={"n_trials": int(os.environ.get("TRAINING_TRIALS", "20"))},
        concurrency_limit=1,
    )
    monitoring = monitoring_flow.to_deployment(
        name=MONITORING_DEPLOYMENT,
        entrypoint_type=EntrypointType.MODULE_PATH,
        interval=MONITORING_INTERVAL,
        # A run due while the previous one still holds the slot is cancelled, not queued, so
        # slow runs never pile up; the next run picks up whatever is pending.
        concurrency_limit=ConcurrencyLimitConfig(
            limit=1, collision_strategy=ConcurrencyLimitStrategy.CANCEL_NEW
        ),
    )
    return [training, monitoring]


def main() -> None:
    serve(*deployments())


if __name__ == "__main__":
    main()
