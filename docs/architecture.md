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
- **Monitoring and drift:** the simulator replays 2024 entries (optionally with injected manipulation)
  and releases their ground truth after a fieldwork delay. The Prefect `monitoring_flow` computes
  Evidently data drift, model performance on released labels, and the first-digit profile test against
  the 2023 reference bundle, and writes them to PostgreSQL. When the retraining rule fires (the
  population drift alert's criteria), it claims the window in `retraining_events` and submits the
  `training` deployment without waiting; that run trains on released (audited) labels only and
  records its outcome on the event. A retrained version is promoted only if it passes the
  promotion gate.
- **Alerts:** Grafana reads Prometheus and PostgreSQL, fires the alerts defined as code, and delivers
  notifications to `alert-sink`, which logs them as proof of delivery.
- **CI/CD:** GitHub Actions runs lint, unit and integration tests in the single required `ci` check and,
  on merge to `main`, publishes every custom image to GitHub Container Registry.
