"""Prefect deployment names, shared by the runner that serves them and the code that starts them.

A module of its own: ``jerisk.flows_runner`` imports the monitoring flow, so the monitoring flow
cannot import the runner to name the training deployment it submits.
"""

TRAINING_DEPLOYMENT = "training"
