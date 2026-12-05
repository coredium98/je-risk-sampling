# Architecture

> **Status:** target architecture from the approved design. Components are added task by task;
> the diagram is re-checked against the code before the final submission so that it matches
> what `docker compose up` actually starts.

The diagram lives in one place only, the [README's Architecture section](../README.md#architecture), so the two views
cannot drift.

## How to read it

- **A user's request (arrows 1–5):** Auditor → Frontend → `POST /score` on the Model API → the API calls the
  model it holds in memory (an immutable registry version, loaded at start and swapped on refresh — no registry
  call per request) → the score and band go back to the frontend; the raw entry and the prediction are logged
  to PostgreSQL. Prometheus scrapes the API's `/metrics`.
- **Training:** the Prefect `training_flow` downloads the DIB ledger from Zenodo (checksum-verified),
  runs the experiments tracked in MLflow, registers the selected run's model artifact and promotes it to the
  `production` alias behind a promotion gate.
- **Monitoring and drift:** the simulator replays 2024 entries (optionally with injected
  manipulation) and releases their ground truth after a fieldwork delay. Two components share the
  work. The Prefect `monitoring_flow` (`flows` container, `jerisk.monitoring.flow`) closes the
  windows and prepares them in PostgreSQL: the data and performance passes, each window's entries
  and features, the version's reference and calibration, the first-digit test against the 2023
  reference bundle, and the released labels. The `monitoring` container (Evidently,
  `monitoring/app.py`) reads those prepared windows, computes the `drift` and `classification`
  metrics, and writes those rows. A missing drift share therefore points at the `monitoring`
  container; a missing pass points at the flow.
- **Retraining:** at the end of each run, `monitoring_flow` makes the retraining decision from those
  rows (`jerisk.monitoring.rules`): the population drift alert's criteria, judged by the database
  clock under a lock. It claims the window in `retraining_events` and submits the `training`
  deployment without waiting. The event moves `claimed` → `submitted` → `training` → `trained` |
  `failed`, and each monitoring run reconciles the events in progress with Prefect and the MLflow
  registry. The training run owns one attempt of the event, trains on released (audited) labels
  only, and records its outcome on the event. A permanent decision error is recorded once per
  window in `retraining_decision_errors`. A retrained version is promoted only if it passes the
  promotion gate.
- **Alerts:** Grafana reads Prometheus and PostgreSQL, fires the alerts defined as code, and delivers
  notifications to `alert-sink`, which logs them as proof of delivery.
- **CI/CD:** GitHub Actions runs lint, unit and integration tests in the single required `ci` check and,
  on merge to `main`, publishes every custom image to GitHub Container Registry.
