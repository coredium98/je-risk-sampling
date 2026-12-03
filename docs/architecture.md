# Architecture

> **Status:** target architecture from the approved design. Components are added task by task;
> this diagram is re-checked against the code before the final submission so that it matches
> what `docker compose up` actually starts.

```mermaid
flowchart LR
    subgraph ingest["Data and training"]
        zenodo[("Zenodo<br/>DIB ledger CSV")]
        train["Prefect training_flow<br/>download, validate, features,<br/>experiments, select, register"]
    end
    subgraph registry["Model management"]
        mlflow["MLflow tracking server<br/>runs, params, metrics"]
        reg[("MLflow registry<br/>je-risk @production<br/>+ reference bundle")]
    end
    subgraph serving["Serving"]
        user(("Auditor"))
        fe["Frontend<br/>score form, Build a sample"]
        api["Model API FastAPI<br/>/score /sample /health /metrics"]
    end
    subgraph store["Storage"]
        pg[("PostgreSQL<br/>scored_entries, predictions,<br/>ground_truth, monitoring_metrics,<br/>retraining_events, working_papers")]
    end
    subgraph monitoring["Monitoring"]
        sim["Traffic simulator<br/>2024 replay, drift injection"]
        mon["Prefect monitoring_flow<br/>Evidently drift and performance,<br/>first-digit profile test"]
        prom["Prometheus"]
        graf["Grafana<br/>dashboards and alerts as code"]
        sink["alert-sink<br/>notification receiver"]
    end
    subgraph cicd["CI/CD side lane"]
        gha["GitHub Actions<br/>ci: lint, tests, integration"]
        ghcr[("GitHub Container Registry")]
    end

    zenodo -->|download + checksum| train
    train -->|log runs| mlflow
    train -->|register + promote| reg
    reg -->|load immutable version| api
    user -->|submit entry| fe
    fe -->|POST /score| api
    api -->|score + band| fe
    api -->|log entry + prediction| pg
    sim -->|POST /score| api
    sim -->|ground truth after fieldwork delay| pg
    api -->|/metrics scrape| prom
    pg -->|predictions + released labels| mon
    reg -->|reference bundle| mon
    mon -->|metrics| pg
    mon -->|claim window then retrain| train
    prom --> graf
    pg --> graf
    graf -->|webhook| sink
    gha -->|build and push images| ghcr
```

## How to read it

- **A user's request:** Auditor → Frontend → `POST /score` on the Model API → the API scores with the
  model version loaded from the registry → returns the score and band to the frontend, and logs the
  raw entry and the prediction to PostgreSQL. Prometheus scrapes the API's `/metrics`.
- **Training:** the Prefect `training_flow` downloads the DIB ledger from Zenodo (checksum-verified),
  runs the experiments tracked in MLflow, registers the selected model and promotes it to the
  `production` alias behind a promotion gate.
- **Monitoring and drift:** the simulator replays 2024 entries (optionally with injected manipulation)
  and releases their ground truth after a fieldwork delay. The Prefect `monitoring_flow` computes
  Evidently data drift, model performance on released labels, and the first-digit profile test against
  the 2023 reference bundle, writes them to PostgreSQL, and — when the retraining rule fires — claims
  the window and starts `training_flow` on audited data only.
- **Alerts:** Grafana reads Prometheus and PostgreSQL, fires the alerts defined as code, and delivers
  notifications to `alert-sink`, which logs them as proof of delivery.
- **CI/CD:** GitHub Actions runs lint, unit and integration tests in the single required `ci` check and,
  on merge to `main`, publishes every custom image to GitHub Container Registry.
