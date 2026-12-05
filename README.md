# Journal Entry Risk Sampling

The goal: an MLOps system that scores journal entries for audit risk, builds reproducible risk-based samples, and monitors the population, because in audit, drift is the finding. Built for INSY 684 by Zacharie Houle with two AI agents as declared teammates. **Status: complete.** One `docker compose up` starts a stack that trains, registers and smoke-tests a model, then serves it through a scoring API and a frontend. The frontend also builds reproducible risk-based samples, stored as downloadable working papers. A traffic simulator replays the 2024 ledger through the API, a monitor measures drift, first-digit and model-performance metrics per window, Grafana alerts on a possible manipulation and delivers the notification to a webhook receiver, and when the same criteria are met the monitoring flow starts retraining on audit labels that have been released. The retrained model is promoted only if it passes the promotion gate.

## Problem

An audit team can score every journal entry in a ledger, but inspecting the supporting documents for each entry takes staff time. If the team can examine K entries, which selection gives it the best chance of finding an exception worth investigating? This project compares three ways to spend the same review budget: a random selection, conventional journal entry tests (JET), and a model that ranks entries by risk.

The benchmark uses the DIB synthetic general ledger. The 2023 entries supply training data and a separate holdout; the simulator replays 2024 in posting order. Success is measured by top-K hit rate: the share of selected entries carrying the generator’s anomaly label. A default budget of 1% makes the methods comparable. In **Build a sample**, the auditor can change K to suit the engagement objective and the time available. [Data attribution](#data-attribution) · [Evaluation design](docs/field-journal.md?plain=1#L16-L45)

A high score gives the auditor a reason to request evidence. For example, an unusual posting date warrants checking the transaction against the invoice and the period in which the goods were received. Conclusions depend on that work and apply to the items examined. A change in the wider ledger population also deserves investigation: the system monitors drift and restricts retraining to released audit outcomes. [PCAOB AS 1105, paragraphs .22–.27](https://pcaobus.org/oversight/standards/auditing-standards/details/AS1105) · [Retraining](#retraining)

## Architecture

The diagram matches the services in `docker-compose.yml` (postgres, mlflow, prefect, flows, bootstrap, api, monitoring, frontend, simulator, prometheus, alert-sink, grafana) and the CD workflow (`.github/workflows/cd.yml`). Its edges were checked against `docker-compose.yml`, that workflow and the code at commit `33eb4ae`. The Prefect `monitoring_flow` (in the `flows` container) and the Evidently `monitoring` container are separate nodes: the flow prepares the windows, the container computes the drift and classification metrics from them. Numbered arrows trace a user's request from the frontend to the model.

```mermaid
flowchart LR
    subgraph ingest["Data and training"]
        zenodo[("Zenodo<br/>DIB ledger CSV")]
        boot["bootstrap<br/>first model, smoke score"]
        prefect["Prefect server<br/>training and monitoring deployments"]
        train["flows container: training_flow<br/>download, validate, features,<br/>experiments, select, register"]
    end
    subgraph registry["Model management"]
        mlflow["MLflow tracking server<br/>runs, params, metrics, artifacts"]
        reg[("MLflow registry<br/>je-risk @production<br/>+ reference bundle")]
    end
    subgraph serving["Serving"]
        user(("Auditor"))
        fe["Frontend<br/>score form, Build a sample, review"]
        subgraph apibox["Model API FastAPI"]
            api["/score /sample /feedback /health /metrics"]
            model["Loaded model<br/>immutable version in memory"]
        end
    end
    subgraph store["Storage"]
        pg[("PostgreSQL<br/>scored_entries, predictions,<br/>ground_truth, monitoring_metrics,<br/>retraining_events, working_papers")]
    end
    subgraph monitoring["Monitoring"]
        sim["Traffic simulator<br/>2024 replay, drift injection"]
        mon["flows container: monitoring_flow<br/>windows, reference, calibration,<br/>first-digit test, retraining decision"]
        evid["monitoring container<br/>Evidently drift and classification metrics"]
        prom["Prometheus"]
        graf["Grafana<br/>dashboards and alerts as code"]
        sink["alert-sink<br/>notification receiver"]
    end
    subgraph cicd["CI/CD side lane"]
        gha["GitHub Actions<br/>ci: lint, tests, integration<br/>cd: build and push on main"]
        ghcr[("GitHub Container Registry<br/>6 custom images")]
    end

    zenodo -->|download + checksum| train
    boot -->|run training deployment if no matching production model| prefect
    boot -->|"read production alias + code digest, load model, smoke score"| reg
    prefect -->|runs| train
    prefect -->|runs every 2 min| mon
    train -->|log runs and model artifacts| mlflow
    mlflow -->|selected run's model artifact| reg
    train -->|register + promote| reg
    mlflow -->|backend store| pg
    reg -->|alias resolved, version loaded at start and on refresh| model
    user -->|1 submit entry| fe
    fe -->|"2 POST /score?explain=true"| api
    api -->|3 predict| model
    model -->|4 score| api
    api -->|"5 score, band, up to 3 upward factors (TreeSHAP)"| fe
    fe -->|"POST /sample, POST /feedback, GET /sample/{id}.md"| api
    api -->|log entry, prediction, feedback, working paper| pg
    zenodo -->|"2024 replay via shared ledger cache"| sim
    sim -->|POST /score| api
    sim -->|ground truth after fieldwork delay| pg
    prom -->|"scrapes /metrics"| api
    pg -->|predictions + released labels| mon
    reg -->|"model version + reference bundle"| mon
    zenodo -->|"2023 holdout for calibration"| mon
    mon -->|prepared windows, passes, thresholds| pg
    pg -->|prepared windows| evid
    evid -->|drift and classification metrics| pg
    mon -->|drift alert criteria: claim window, start training without waiting| prefect
    pg -->|released labels only| train
    train -->|event outcome| pg
    prom --> graf
    pg --> graf
    graf -->|webhook| sink
    gha -->|build and push images| ghcr
```

How to read it: [docs/architecture.md](docs/architecture.md).

## Setup

Run `docker compose up -d` from a clean clone. An `.env` file is optional. The first start downloads and verifies the DIB ledger, runs the training matrix through Prefect, promotes the first model and scores three fixture entries. Follow progress with `docker compose logs -f flows bootstrap`. The bootstrap container exits successfully after printing `je-risk v1 promoted; smoke score ok`.

On the first start, Compose can print `pull access denied` for repository-built images tagged `:local` (in the final clean-clone run: the frontend, monitoring, alert-sink and API images), then builds them. This is expected: these images are not published under that tag.

Allow **15–30 minutes for the first start** because it trains the full matrix with `TRAINING_TRIALS=20` (20 trials per model family and feature tier). On macOS Docker Desktop, the latest clean-clone run, at `7f96f9c` with no `.env` and images built from scratch, took **21 min 12 s** for `docker compose up -d` to return, after the image build, 20 trials per family/tier and promotion. The bootstrap container exited with code 0 after printing the smoke-score line. Later starts reuse a production model with a matching code digest. If the digest differs, bootstrap runs the training deployment once and checks the resulting production version before scoring.

Once bootstrap has exited, the model API starts and the [frontend](http://localhost:8080) scores an entry typed in its form (posting dates in the audited period 2023–2024). The [API](http://localhost:8000/docs) serves `POST /score`, `POST /sample`, `GET /sample/{id}`, `GET /sample/{id}.md`, `POST /feedback`, `GET /health` and `GET /metrics`. It polls the MLflow production alias, waiting `MODEL_REFRESH_SECONDS` (default 60 seconds) between checks. It switches to a compatible version after loading it successfully and confirming that the alias still points to it.

![Score page in the final clean-clone run: a scored entry in the Low risk band at 9.0%, with three selected upward factors and the review form](docs/img/score-page.png)

The Score form requests `POST /score?explain=true`. For LightGBM it lists up to three **selected upward factors**, with their observed values, ranked by native TreeSHAP contribution. Positive contributions increase the model’s raw log-odds relative to its expected output. Other factors can offset them. The API includes numerical contributions in log-odds. Individual training-user indicators, an unset `user_unknown` indicator and absent account indicators are excluded before ranking. Factors specific to the entry's user are not shown. When one would otherwise rank in the raw top list, the API sets `user_factors_withheld` and the Score page displays that sentence. An empty list means no eligible upward factor. Isolation Forest returns a scaled ranking score and explicit `null` contributions when explanations are requested. Ordinary score requests omit `contributions` and skip attribution. The API calculates these factors on request and does not store them. The regenerated working paper shows the rule-based reasons saved with its sample.

Open [Prefect](http://localhost:4200) and select **Deployments → training → Run** to train again. In [MLflow](http://localhost:5001), select **Model training → je-risk-sampling → Runs**. MLflow listens on port 5000 inside Compose. Its host port defaults to 5001. See [.env.example](.env.example) for port and trial-budget overrides.

In that same clean-clone run (2026-12-05), the memory summed over the containers peaked at about **2.9 GiB** during the first training (`docker stats` sampled about every 110 s, so the true peak may be slightly higher). A retraining peaked at about **3.7 GiB** in an earlier real-stack check at `ad003fb`.

Services are at [frontend](http://localhost:8080) (`FRONTEND_PORT`), [model API](http://localhost:8000/docs) (`API_PORT`), [Prefect](http://localhost:4200) (`PREFECT_PORT`), [MLflow](http://localhost:5001) (`MLFLOW_PORT`, default 5001), [Prometheus](http://localhost:9090) (`PROMETHEUS_PORT`) and [Grafana](http://localhost:3000) (`GRAFANA_PORT`).

**Development credentials.** Every password in `docker-compose.yml` has a local development default, so `docker compose up` works with no configuration: the Postgres user and password (`POSTGRES_USER`, `POSTGRES_PASSWORD`), the Grafana admin (`admin` / `jerisk-dev`, `GRAFANA_ADMIN_USER`, `GRAFANA_ADMIN_PASSWORD`) and the Grafana read-only database role (`GRAFANA_PG_USER`, `GRAFANA_PG_PASSWORD`). All published ports bind to 127.0.0.1. For anything beyond a local demo, override them through `.env` (see [.env.example](.env.example)).

**Docker memory.** Give Docker at least **4 GiB**. These figures come from a clean
`docker compose up` on 2026-12-04, with the full DIB ledger and `docker stats` sampled every
5 s:

- the whole stack peaked at **2.9 GiB**;
- `flows` peaked at **1.3 GiB** during training;
- the MLflow server peaked at **0.6 GiB**. Compose starts it with 2 web workers and with
  MLflow's job execution turned off (`MLFLOW_WORKERS`, `MLFLOW_SERVER_ENABLE_JOB_EXECUTION`).
  With MLflow's defaults (4 workers, a job runner and 8 job consumers) it held 2.6 GiB, and
  the stack peaked at 4.7 GiB;
- the monitoring run that prepared the 40,851-row reference table and its calibration windows
  peaked at **0.5 GiB** (flow-run RSS);
- the `monitoring` container peaked at **0.5 GiB** while computing the 200 calibration drift
  shares;
- `api` and `simulator` stayed at about 0.5 GiB each; `prefect` and `postgres` stayed under
  0.25 GiB.

A Docker VM shared with other stacks can kill `flows` and `prefect` for lack of memory (exit
code 137).

To run LightGBM directly on macOS, install the OpenMP runtime with `brew install libomp`. When running in Docker, the API and flows images install `libgomp1` themselves.

The training flow (`python -m jerisk.training.flow --register`) is a Prefect flow. Without a Prefect server it starts a temporary one whose database lives in `PREFECT_HOME` (default `~/.prefect`, shared by every Prefect project on the machine). Set a per-project home to keep it separate, for example `PREFECT_HOME=$PWD/.prefect-local python -m jerisk.training.flow --register` (`.prefect-local/` is git-ignored). The tests always use a temporary `PREFECT_HOME`.

## Teardown

Run `docker compose down` to stop the stack and preserve its data. Adding `-v` removes the project volumes, including both databases, model artifacts, Prefect history and the downloaded ledger.

## Tests

CI runs these commands (`.github/workflows/ci.yml`), in three parallel jobs behind the single required `ci` check. Run them from the repository root with Python 3.11.

```bash
# Lint and unit tests (job "lint and unit tests")
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest -m "not integration"
docker run --rm -v "$PWD/prometheus/tests:/tests:ro" --entrypoint promtool \
  prom/prometheus:v3.16.0 test rules /tests/api-alerts.test.yml

# Monitoring image tests (job "monitoring image tests")
docker build --target test -t jerisk-monitoring:test monitoring
docker run --rm jerisk-monitoring:test

# Integration tests (job "integration tests")
docker compose -f docker-compose.ci.yml up -d --wait
pytest -m integration
docker compose -f docker-compose.ci.yml down -v
```

The `docker build` line is the local equivalent of the workflow's `docker/build-push-action` step (context `monitoring`, target `test`, tag `jerisk-monitoring:test`, layer cache aside).

| Test category | Test |
|---|---|
| Data validation: required columns present, no missing target | `tests/test_data.py::test_missing_column_fails`, `tests/test_data.py::test_missing_label_fails` (the target column is required), `tests/test_data.py::test_null_label_fails` (a missing target value is rejected) |
| Preprocessing: a known input produces the expected features | `tests/test_features.py::test_known_entry_features` |
| Model beats a naive baseline | `tests/test_registry.py::test_registered_artifact_beats_random` |
| Model output: valid range, and one input field moves the score the expected way | `tests/test_registry.py::test_scores_in_unit_interval`; `tests/test_registry.py::test_one_feature_moves_risk` changes one input field, the entry time, from 10:00 to 23:30 with everything else equal, and the score rises. That field feeds two model features, the posting hour and the after-hours flag. |
| Drift detection: injected drift is flagged and triggers retraining | `monitoring/tests/test_app.py::test_injected_window_high_drift`, `monitoring/tests/test_app.py::test_clean_window_below_and_injected_window_above_the_threshold`, `tests/test_retraining.py::test_high_drift_triggers`, `tests/test_retraining.py::test_monitoring_submits_once_per_window` |
| Integration: the API container takes a request | `tests/test_api_integration.py::test_scored_entry_and_prediction_are_stored` sends a score request to the API container and checks the stored entry and prediction; `tests/test_api_integration.py::test_metrics_count_the_requests`, run after it, checks that `/metrics` exposes the `/score` request series (both against the `docker-compose.ci.yml` stack) |

The `monitoring/tests` file runs inside the monitoring image test above, not in `pytest -m "not integration"`.

## Injecting drift and monitoring

Switch drift on and off with the control file described under [Traffic simulator](#traffic-simulator). The sections below cover the dashboards and alerts, the simulator, the monitoring flow, retraining, and a walk-through of the drift alert.

### Dashboards and alerts

Prometheus, Grafana and the alert receiver start with the rest of the stack. They're provisioned from files in [`prometheus/prometheus.yml`](prometheus/prometheus.yml) and [`grafana/provisioning/`](grafana/provisioning/).

- [Prometheus](http://localhost:9090) scrapes the API's `/metrics` every 15 seconds. **Status → Target health** shows the `api` target as UP once the API has started.
- [Grafana](http://localhost:3000) logs in as `admin` / `jerisk-dev` (dev defaults; override with `GRAFANA_ADMIN_USER` and `GRAFANA_ADMIN_PASSWORD`). Open **Dashboards → JE risk sampling** for request rate, p50/p95 latency, error rate and model refresh failures. **Population monitoring** repeats request rate, latency and error rate in its **API traffic** row, above the drift panels, so one dashboard shows traffic, latency, errors and drift.
- Open **Dashboards → Population monitoring** for population drift, first-digit MAD, model performance and window status. **Possible manipulation — investigate** fires when the latest fully measured window exceeds its version’s calibrated drift-share threshold. [Reproduce the alert and see the screenshots](#see-the-drift-alert).
- **Retraining triggered** fires for 10 minutes after a retraining claim or a failure, including a failure that occurs after the claim alert has resolved. Open **Retraining events** for the current state and promotion outcome.
- The **API degraded** alert fires when more than 5% of `/score` responses are server errors over the last 5 minutes, or when `/score` p95 latency over the last 5 minutes is above 1 s, for at least 1 minute. An idle API is healthy: it exports its `/score` series at 0 from startup, so a first burst of errors counts too. The **API down** alert fires when an API that Prometheus has seen up can't be scraped for 1 minute, and keeps firing until a scrape succeeds again, however long the outage (as long as Grafana keeps its own data volume). It doesn't fire during the first start, while the API doesn't exist yet. It does fire after `docker compose down` and `up` within a day of the last run, while the API waits for bootstrap, because the API really is down then. The **API telemetry missing** alert (a warning, distinct from an outage) fires when Prometheus has no API target, or scrapes the API but misses any of the `/score` series the other alerts read: the success or error outcome counter, the latency count, or the latency histogram buckets that p95 is computed from. The Prometheus queries of these alerts are tested with `promtool` in [`prometheus/tests/`](prometheus/tests/). Grafana sends every notification to the `alert-sink` webhook, which writes one JSON line per notification. To see them, run `docker compose logs alert-sink | grep '"event": "notification"'`.

Grafana reads the `jerisk` database through a read-only role (`GRAFANA_PG_USER` / `GRAFANA_PG_PASSWORD`, default `grafana_ro` / `grafana-ro-dev`). The role can select from every table, including tables added later, but can't write, create tables, temporary tables or large objects, or connect to any other database (`mlflow`, `postgres`, `template1`). Postgres creates the role only when it initialises an empty data volume. If your volumes were created before this change, run `docker compose down -v` once to recreate them; this deletes the stack's data.

Ports default to 9090 and 3000 on 127.0.0.1. Override them with `PROMETHEUS_PORT` and `GRAFANA_PORT`; links in alert notifications follow `GRAFANA_PORT`.

### Traffic simulator

Start the default stack with `docker compose up -d`. Once the API is healthy,
the simulator replays the 2024 ledger once in posting-date order. Compose targets
three entries per second (about 900 in five minutes). Only scoring fields reach the API. After a
successful score, the simulator records the audit outcome in `ground_truth`.
Consumers must select rows with `released_at <= now()`; the default delay is
180 seconds from submission. On restart, replay continues after the furthest entry in the schedule
with recorded ground truth. Enabling drift does not backfill skipped synthetic
entries or retry earlier client rejections.
Transport failures and server errors retry with exponential backoff for up to
five minutes per entry. Compose restarts the simulator after a longer outage. Client errors are
counted and logged with the posting ID and response, and replay continues.
If the API stored a prediction but its response was lost, retrying can add a
second prediction for that ID.

With the default `DRIFT_SOURCE=manipulation`, drift is off by default. When enabled, synthetic entries make up approximately
30% of the scheduled population. The fixed seed keeps injected IDs and contents
stable across restarts. For rows with `is_injected=1`, markings 1–4 identify
fabricated amounts, round amounts, duplicates under new IDs, and after-hours
entries by a new user, respectively. Original entries keep their DIB markings.

Switch drift during replay with
`docker compose exec simulator sh -c 'echo on > /control/drift'`. Write `off`
to the same file to disable injection. The simulator checks it every minute.

Run `DRIFT_SOURCE=generator DRIFT=on docker compose up -d simulator` to replace the replay
with 320 generated 2024 sales. This fixed batch uses the DIB notebook’s sales factory with
its price multiplier raised from 1.03 to 3.09. The control file applies only to manipulation
mode. The `gen-` posting ID prefix identifies generated sales in delayed ground truth.
These sales carry `is_injected=0`,
`label=0` and `marking=0`. Rebuild the batch offline with `python -m simulator.generator`.
The vendored notebook and derived batch use [DIB General Ledger Data by Jan Gronewald,
Sebastian Stephan, Alexander Rombach and Peter Fettke](https://doi.org/10.5281/zenodo.22014653)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Stop traffic with `docker compose stop simulator` and resume with
`docker compose start simulator`. Use `docker compose down` to stop the stack.
The control setting and ground truth persist in named volumes.

### Monitoring

Two containers share the work. Every 2 minutes the `flows` container runs the Prefect
deployment **monitoring_flow/monitoring**. It cuts the scored traffic into closed 5-minute
windows. A window holds every entry scored in it, at its latest prediction within that window,
so a prepared window never changes and an entry sent again later also counts in the later
window. For each window of at least 300 entries it loads the
model version that scored most of the window's entries and builds the window's features with
that model. It also runs the first-digit test and, once the audit labels are released
(`LABEL_DELAY_SEC` + 60 s after the window closes), the top-K hit rate at the 1% budget. All
of it is written to Postgres. A window with fewer than 300 entries is `insufficient_data`
without any model being loaded. A metric that cannot be computed (for example the digit test)
is `unavailable` on its own, with a reason code. Only a transient failure is retried:
Postgres unreachable or refusing the connection, a lost connection or a transient SQLSTATE
(class 08 or 53, 57P01, 57P02, 57P03, 40001, 40P01); the MLflow server, the artifact store or
the ledger host unreachable, a TLS disconnect (an EOF, a close-notify, a reset, a broken pipe
or a timeout), or the connection lost while a response body is received (a chunked or
fixed-length body cut short); an HTTP 408, 429 or 5xx answer (from the registry, in plain text
or JSON, from the artifact store or from the ledger host), or a temporary MLflow error code
(`TEMPORARILY_UNAVAILABLE`, `DEADLINE_EXCEEDED`, `REQUEST_LIMIT_EXCEEDED`,
`RESOURCE_EXHAUSTED`). A failed artifact file transfer is judged by
its own error, which MLflow's download would otherwise hide. Nothing is written and the next
run starts again from the same window. A connection that fails before any session exists is
always retried, because nothing can be written without it, not even an `unavailable` row. A
wrong password or a missing database also arrives this way: psycopg reports it without a
SQLSTATE, like an unreachable server, and does not tell these cases apart. It needs an
operator to fix the configuration; until then no window can be recorded in that database, and
the same error is logged on every run. An answer of the MLflow server to a registry or run
lookup, in plain text or JSON, is judged by its HTTP status alone (`REGISTRY_STATUS_TABLE` in
`src/jerisk/monitoring/flow.py`): 408, 429 and every 5xx are transient; 401 and 403 are
`registry_denied`; 404 is `model_missing` for the reads that resolve the version (the version
lookup and the `models:/` repository's download URI) and `processing_failed` for the run
lookup; any other 4xx, and a 2xx or 3xx answer the client cannot use, is `registry_unusable`.
That includes a 200 MLflow accepts but that does not hold what was asked for: an empty body,
`{}` or `200 OK` (which MLflow reads as `{}`), a field of the wrong type, a version with
another name or number or no run, a run with another id, or an empty download URI. The flows
service sets `MLFLOW_HTTP_REQUEST_MAX_RETRIES=2` and `MLFLOW_HTTP_REQUEST_TIMEOUT=30` in
`docker-compose.yml`, as `docker/api.Dockerfile` does for the API, so that MLflow's own retries
(7 by default, with a growing backoff) do not delay a verdict by minutes; the classification
does not depend on them. Every other failure is permanent, other database errors
and HTTP 4xx answers included, and so is every TLS failure that is not a disconnect, and an
answer at the registry's address that the MLflow client cannot use: the window is written once
as `unavailable` with a reason code (`model_missing`, `registry_denied` for a refused version
or run lookup, `registry_unusable` when the configured registry address does not serve this
client's request: an HTTP 405 or 410, a 200 that is not JSON such as a proxy's login page or
a 200 that does not hold the version, run or download URI asked for, a redirect loop or a
download URI no artifact store can read, `tls_untrusted` for a certificate
the client does not trust, `tls_failed` for any other TLS failure such as an `https://` URL on
a plain HTTP port, `code_digest_mismatch`, `bundle_missing`, `bundle_invalid`, `model_invalid`,
…, or
`processing_failed` for an unexpected error, logged
with its traceback), and monitoring moves on to the next window. A window that fails while
it is read or while its scoring version is chosen is written the same way, as
`window_load_failed` under the reserved model version `unknown`; once the version is chosen,
any later failure is stored under that real version. Registry versions are always
integers, so `unknown` never names a real version, and no model, bundle or reference is
loaded for it. A run that wrote any `processing_failed` or `window_load_failed` window (an
error in our own code rather than bad input) still writes every window, then ends **Failed**
in Prefect; the next run does not retry those windows. If writing the `unavailable` rows
itself fails, that window stays pending and is retried, and the run stops preparing windows
there. Training runs one at a time and never holds monitoring up.

The `monitoring` container runs Evidently 0.7.23 on pandas 2. Evidently does not support
pandas 3 yet ([evidently#1974](https://github.com/evidentlyai/evidently/issues/1974)), so it
is kept apart from the rest of the code. Every `MONITORING_INTERVAL_SEC` (default 120) it
reads the prepared windows and writes these metrics to `monitoring_metrics`:

- the drift share (`DataDriftPreset`, the window against the model version's 2023 reference
  features). A JSON boolean is accepted only in the 0/1 indicator columns that the `flows`
  container declares with the reference (`indicator_columns`, from the feature code), never
  inferred from the stored values;
- precision and recall of `score >= 0.5` against the released labels.

The same rule holds here: only a database that cannot be reached or refuses the connection, a
lost connection or one of the transient SQLSTATEs listed above leaves a window pending for the
next run; any other database error is permanent. A wrong password or a missing database is
retried the same way: it needs an operator to fix the configuration; until then no window can
be recorded in that database, and the same error is logged on every run. Prepared data that
can never give a metric (for example `features_invalid`,
`columns_invalid`, `calibration_invalid`) and any other error, Evidently's included
(`processing_failed`), are written once as `unavailable` with that reason code and never
retried, so they hold up neither the next window nor a later run. Before running Evidently,
the worker checks that it read as many window rows as the pass recorded (`n_entries`, and the
data pass's count for a performance pass); if any are missing, it writes the metrics once as
`unavailable` with `window_rows_incomplete` instead of measuring a smaller window. A run that wrote any
`processing_failed` row ends with one ERROR log line counting them; the container keeps
running. If writing the `unavailable` rows itself fails, that item stays pending and is
retried by the next run, and the other items carry on.

For each model version it also calibrates the drift-share threshold on normal traffic, the
same way the first-digit threshold is calibrated. It takes 200 windows of 300 label-0 entries
from the calibration half of the 2023 holdout, computes each window's drift share, and stores
their 0.99 quantile in `monitoring_thresholds`. On the full 2023 reference (40,851 entries;
5,064 label-0 calibration entries) this took 174 s for the first model version (2026-12-04,
Docker Desktop on Apple silicon) and gave a threshold of 0.0909. A window's drift alerts when
its drift share is strictly above that threshold.

On the full 2024 replay cut into 600-entry windows, this threshold was measured on the
windows from late April to December. No clean window was above it, and every window with the
simulator's 30% injection was above it. Clean windows often sit exactly at 0.0909, so the
comparison must stay strict. With 300-entry windows (a slower simulator), 8.6% of clean
windows were above the threshold.

The first-digit test is recorded for each window and available for the Population monitoring dashboard (the first-digit MAD panel),
but it does not raise alerts. For each model version the `flows` container stores its
threshold in `monitoring_thresholds` (metric `digit_mad`, `alerts = false`), with the same
calibration as the model's registry record: 200 random windows of 300 label-0 entries from
the 2023 holdout's calibration half, 0.99 quantile. The record in the registry bundle is left
as it is. Each window's digit status (pass or fail) is compared against the stored row. The
row is written once per version, by its first window of at least 300 entries. When it cannot
be calibrated, the row is written once as `unavailable` with its reason: the holdout's code
(for example `holdout_mismatch`), `threshold_unavailable` when the calibration refuses the
holdout's amounts, or `processing_failed` for an unexpected error (the run then ends
**Failed**, as above). Only a transient failure is retried. Every later window of that version
with at least 300 entries has an `unavailable` digit status (`threshold_unavailable`) and keeps
its drift and performance passes (a smaller window stays `insufficient_data`, as above); other
versions are not affected. A digit profile in the bundle that is not nine finite
non-negative shares summing to one is refused when the bundle is loaded (`bundle_invalid`).

The study behind this decision (2026-12-04, full DIB data) observed a year-over-year shift in
the first-digit profile: the mean absolute deviation from the training profile is 0.0126 over
all 2024 entries, against 0.0030 for the label-0 entries of the 2023 holdout (0.00257 for the
whole holdout). On the 2024 replay in 600-entry windows, every calibration tried (random or
consecutive 2023 windows, longer windows, the first quarter of 2024) alarmed on more than 5% of
unmodified evaluation windows. These windows are the replayed 2024 traffic without injection,
not label-0-only traffic: 60 of the 63 contain native DIB label-1 entries. The best
calibration, the current one, alarmed on 12.7% (8 of 63) of them. Missing the 5% bound set
before the study is the reason the alert is withheld. In the study's fixed-mixture blocks
with 30% injected traffic, every window was above the threshold, and the lowest injected
window (0.0286) was above the highest unmodified one (0.0259). That separation is specific to
those blocks: with the simulator's default seed and whole-stream injection, the lowest injected
window at 30% (0.02328) was below the highest unmodified one (0.02590), although all 91
injected evaluation windows still exceeded the threshold.

While a version's threshold is pending, windows still get their drift share, judged once the threshold exists.

Follow it with `docker compose logs -f monitoring`.

#### Retraining

At the end of each monitoring run, the `flows` container applies the retraining rule
(`jerisk.monitoring.rules`). It fires exactly when the "Possible manipulation — investigate"
population alert would at the moment of the claim, judged by the database clock once the claim
lock is held. The latest window with an `ok` data pass and an `ok` drift share must be at most
15 minutes old at that moment, have at least 600 entries and a known model version, and follow a
data pass of the same version 5 minutes earlier. Its drift share must be strictly above that
version's `drift_share` threshold (status `ok`, `alerts = true`). A measurement that expires,
or a newer normal measurement that lands, while the run waits for the lock prevents the claim.
The first-digit test never triggers retraining: a digit `fail` on the triggering window is only
recorded, as the reason `digit_fail`.

Claim: in one transaction under a Postgres advisory lock, the monitoring run reads the database
clock (`clock_timestamp()`, after the lock wait), decides, and writes a `claimed` row in
`retraining_events` (one per window, `UNIQUE(window_end)`).

States: `claimed` → `submitted` → `training` → `trained` | `failed`.

- `claimed`: decided, not yet accepted by Prefect.
- `submitted`: Prefect returned the flow run (`flow_run_id`, `submitted_at`) of this `attempt`.
- `training`: a worker owns the event (`started_at`, its own `flow_run_id`, then the MLflow
  `run_id`, and `registering_at` once it passes its last check before registration).
- `trained`: the version is registered (`new_version`, `promoted`).
- `failed`: a literal code is appended to `reasons`.

Submission: the monitoring run starts the `training` deployment without waiting
(`run_deployment(..., timeout=0)`), so training never holds the monitoring slot. Its parameters
are the event id, `claimed_at` and `attempt`, and its idempotency key is
`retraining-event-{id}-{claimed_at}-{attempt}`, so Prefect returns the existing run when the
same attempt is submitted again. Timeouts, temporary connection failures, 5xx, 408 and 429 leave the event `claimed`.
Permanent errors, including invalid client configuration and untrusted certificates, record
`submit_failed` once.

Reconciliation: every monitoring run first settles the events in progress, then decides, then
submits.

- Every `claimed` event whose current attempt has not expired is submitted with its current
  key. That covers a new claim, a claim whose reply was lost, a submission that failed or whose
  reply was lost, and a resubmitted attempt.
- A `submitted` or `training` event whose flow run has ended, or whose current attempt has
  expired, is looked up in MLflow by its tags (`retraining_event_id`,
  `retraining_claimed_at`). If a version is found, the event becomes `trained` from it, even
  when the worker's own final write was lost. If the promotion tag is missing, reconciliation
  defers while the writer holds the promotion lock, then rereads the version under that lock
  before consulting the alias. When no version is found:
  - an expired attempt gives `claim_expired`;
  - a run that ended before the worker passed its last check before registration
    (`registering_at` empty: `submitted`, or `training` stopped before registering) is
    resubmitted with the next attempt: nothing was registered;
  - a run that ended while `training` past that last check gives `training_lost`.
- A `failed` event whose last reason is `claim_expired`, `training_lost` or
  `reconciliation_failed`, and that recorded an MLflow run, is looked up again for 24 hours
  after failure (`finished_at`). Its worker had passed its first ownership check and may have
  registered after the failure was recorded: for example a worker that Prefect marked CRASHED
  (a lost heartbeat) while it was still registering. If a version is found, the event becomes
  `trained` from it. This is the only way out of `failed`. If that lookup itself fails with a
  permanent error, the event gets `registry_lookup_failed`, which is not in that list, so it
  is not looked up again.

A `submitted` event is left behind when the worker gave it back after a transient failure, or
when the run ended before it started. A `training` event that never reached registration is
left behind when the worker could not write its outcome, for example during a database outage
longer than its retries. For permanent worker failures, Prefect also stores a named Failed
state (`training_failed` or `no_released_labels`). Reconciliation restores that disposition
if the PostgreSQL failure write was lost. A lost release after a transient error permits
another attempt with the same cutoff.

Each event is reconciled on its own. A transient error leaves the event for the next run.
A permanent Prefect state-read error records `prefect_state_unreadable` once for the
attempt and fails that monitoring run. The worker retains ownership. Later passes skip
the Prefect read until expiry, when registry reconciliation resumes. Any other permanent error marks that
event `failed` with `reconciliation_failed` (the error type is logged, never used as a code), the other events
are still settled, and the run ends Failed once. The next run no longer selects that event, so
the same error does not fail every run.

Each event has at most three distinct attempts (`MAX_ATTEMPTS`), all with the original
training cutoff, `claimed_at`. Retrying a submission uses the same attempt key. When a third
retryable attempt ends without registering a version, the event records `retries_exhausted`.

Expiry: each attempt has 60 minutes in total (`CLAIM_EXPIRY`), counted from when the attempt
was created (`attempt_started_at`): the claim for attempt 1, the resubmission for attempts 2
and 3. Submitting the attempt does not restart the clock: `submitted_at` is recorded but is not
used for expiry. Ownership, the checks before registration, reconciliation and the cooldown all
use this per-attempt expiry. The training cutoff stays `claimed_at`.

Ownership: before reading any data, the worker takes the event in one conditional update. The
event must be `claimed` or `submitted`, with the worker's `claimed_at` and `attempt`, and its
current attempt must not have expired by the database clock. Otherwise the worker trains nothing
and fails with one of these codes:

- `claim_expired`: the attempt expired; the event is marked failed if it was still waiting;
- `retraining_event_already_started`: another run owns or trained it, which covers a rerun
  after a lost final write;
- `retraining_event_superseded`: another `claimed_at` (a database reset) or attempt;
- `retraining_event_invalid`: anything else.

The worker checks ownership again once the experiments have selected a run and again just
before registration. If the check fails, nothing is registered. Before that last check, a
transient training error gives the event back to `submitted`, so it is resubmitted, and any
other error marks it `failed` with `training_failed`. After the last check, a version may
already be registered, so an error leaves the event `training` and reconciliation settles it
from the registry: `trained` when the tagged version exists, `training_lost` otherwise.

Cooldown: no window is claimed while a `trained` or `failed` event finished less than 15
minutes ago, or a `claimed`, `submitted` or `training` event's current attempt is less than 60
minutes old (`CLAIM_EXPIRY`). These ages are measured at the claim's own time, read from the
database clock under the lock. A failure waits the same 15 minutes as a success, so a failure
that would repeat is not retried on every window. Failures include `submit_failed`,
`training_failed`, `no_released_labels`, `claim_expired`, `training_lost`,
`retries_exhausted`, `reconciliation_failed` and `registry_lookup_failed`. An expired event
never blocks, so a training run that died without reporting does not stop retraining for good.
A claimed window keeps its event and is never claimed again. One event can block claims for at
most about 3 hours 15 minutes: 3 attempts of at most 60 minutes each from their creation, then
the 15-minute cooldown after the event ends. The end of the last attempt is recorded by the next
monitoring run (every 2 minutes), so the figure can grow by up to one such interval.

Training should finish within 60 minutes of its attempt's creation, waiting for submission
included. A run whose attempt
expires before its last ownership check registers nothing. A run that passed that check
registers its version even if the expiry is recorded meanwhile: the event is first `failed`
with `claim_expired`, then becomes `trained` when the next monitoring run finds the tagged
version.

Decision errors: a permanent error while judging a window is recorded once in
`retraining_decision_errors` as `(window_end, 'decision_failed')`, with a unique index on
`(window_end, code)`, and the run ends Failed. While that window is still the latest measured
one, later runs do not trigger and log the reason `window_decision_failed` (nothing more is
written): like the alert,
the rule never falls back to an older window, so only a newer measured window can trigger. A
permanent error before any window is identified is
recorded with `window_end` null, at most once per hour, and every such run ends Failed. A
transient error records nothing and is decided again next run.

Released labels only: the training run reads the stored entries whose ground truth was released
by the event's `claimed_at`, one row per stored line with the entry's label and marking
(injected entries included). A transient read error is retried 3 times. If the error persists,
the event goes back to `submitted` and the next attempt reads with the same cutoff. The lines
join the training part of the R and RT tier sets, as in `training_flow`; the frozen 2023 holdout
does not change. The event then becomes `trained` or `failed` with `training_failed`. When no
label was released by the claim, nothing is trained and the event is `failed` with
`no_released_labels`. Every training run, bootstrap included, records the posting ids it was fitted
on (`training_ids`) and the extra audited ones (`extra_audited_ids`) in `training_ids.json` on
the MLflow run of its registered version. MLflow shows which entries were used; to check that
each extra id was eligible at the event's `claimed_at`, compare them with the release times in
PostgreSQL (`ground_truth.released_at`).

Retrained is not promoted: every retraining registers a new version of `je-risk`, and the
promotion gate moves the `production` alias only when the candidate's holdout top-K hit rate is
at least production's. Until then the API keeps serving the current production version.

Known limitation: a retrained model promoted while drift is still present. The next windows are scored by the new version, which has no drift threshold until its own calibration finishes (about 7 minutes in the 2026-12-05 live check). During that gap the manipulation rule cannot fire. In that check the alert resolved at 10:54:20 UTC although the 10:50 window (drift share 13.3%) was above the old version's threshold (9.1%); the new version's threshold (8.9%) was calibrated at 10:57:46. A promotion during drift therefore leaves a gap of roughly 7 minutes with no manipulation alert.

The monitoring tables are created by `db/init.sql`, and Postgres runs that script only when
its volume is created. On a stack started before monitoring was added, or with an earlier
version of this monitoring schema (its tables exist but `monitoring_references` has no
`indicator_columns` column), run `docker compose down -v` once to recreate the volumes. No
migration is provided. This deletes the databases and the downloaded ledger, and the next
start trains again. On a stack started before monitoring was added, the `monitoring` service
keeps restarting until then. On a volume with the earlier schema, the `flows` container fails
to write the version's reference (SQLSTATE 42703, undefined column, a permanent error): every
window of 300 entries or more is written `unavailable` with `processing_failed`, the run ends
Failed, and the next runs do not retry those windows (checked on 2026-12-04 against a
throwaway Postgres 16 with the earlier `db/init.sql`).

A volume created with the monitoring schema of #20 as merged (`monitoring_references` has
`indicator_columns`) lacks only the `alerts` column of `monitoring_thresholds`, added by the
first-digit threshold. Until it is added, every write to that table fails with SQLSTATE 42703
(undefined column), a permanent error. To keep the volume's audit history instead of
recreating it, add the column once before starting the new images; every existing row is a
drift-share threshold, which alerts. In `docker compose exec postgres psql -U jerisk -d jerisk`:

```sql
ALTER TABLE monitoring_thresholds ADD COLUMN alerts boolean NOT NULL DEFAULT true;
ALTER TABLE monitoring_thresholds ALTER COLUMN alerts DROP DEFAULT;
```

A volume with the earlier schema (no `indicator_columns`) still needs `docker compose down -v`.

A volume created from `main` before the retraining reconciliation (PR #31) has
`retraining_events` with only the states `claimed`, `trained` and `failed`, none of the new
columns, and no `retraining_decision_errors` table. On such a volume the retraining step fails on
every monitoring run: its first query, the reconciliation's read of the events in progress,
fails with `column retraining_events.attempt does not exist` (SQLSTATE 42703, undefined column,
a permanent error). The data and performance passes still run first, and only the run ends
Failed (checked on 2026-12-05 with one `retraining_step` against a throwaway Postgres 16 built
from `main`'s `db/init.sql`). Bring the volume up to date once before starting the new images,
in `docker compose exec postgres psql -U jerisk -d jerisk` (checked on 2026-12-05: the result
matches a fresh `db/init.sql` on Postgres 16, and the same `retraining_step` then completes):

```sql
BEGIN;
ALTER TABLE retraining_events DROP CONSTRAINT retraining_events_state_check;
ALTER TABLE retraining_events ADD CONSTRAINT retraining_events_state_check
    CHECK (state IN ('claimed', 'submitted', 'training', 'trained', 'failed'));
ALTER TABLE retraining_events
    ADD COLUMN attempt smallint NOT NULL DEFAULT 1,
    ADD COLUMN flow_run_id text,
    ADD COLUMN submitted_at timestamptz,
    ADD COLUMN started_at timestamptz,
    ADD COLUMN attempt_started_at timestamptz,
    ADD COLUMN registering_at timestamptz,
    ADD COLUMN state_read_error text;
CREATE TABLE retraining_decision_errors (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    occurred_at timestamptz NOT NULL,
    window_end timestamptz,
    code text NOT NULL,
    details jsonb NOT NULL DEFAULT '{}'
);
CREATE UNIQUE INDEX retraining_decision_errors_window_code
    ON retraining_decision_errors (window_end, code);
COMMIT;
```

If the volume was already migrated with an earlier draft of this retraining change (PR #31), which had added `registering_at`, only the read-error marker
is new: `ALTER TABLE retraining_events ADD COLUMN IF NOT EXISTS state_read_error text;`.

Alternatively, `docker compose down -v` recreates the volumes from `db/init.sql`; this deletes
the stack's data.

#### See the drift alert

1. Start the stack with `docker compose up -d`. On a fresh stack, wait for bootstrap to promote a model and the simulator to start replaying the ledger. The simulator defaults to drift off. If reusing a stack, run `docker compose exec simulator sh -c 'echo off > /control/drift'` to override a saved toggle.
2. Open [Population monitoring](http://localhost:3000/d/je-risk-population/population-monitoring) in Grafana. Leave drift off for at least ten minutes of scored traffic. Wait until **Population drift** shows both a measured share and the calibrated threshold. First-start calibration and delayed audit labels take additional time. **Window status** gives the pass result and recorded reason for missing measurements.
3. Run `docker compose exec simulator sh -c 'echo on > /control/drift'`. The simulator checks the file once a minute. Allow a complete five-minute window after the switch, then allow for the two-minute Prefect schedule and the Evidently worker’s 120-second polling interval. First-time calibration adds processing time. Watch **Population drift** and **Drift alert** together. To check delivery, run `docker compose logs alert-sink | grep 'Possible manipulation'`. Use the same toggle command with `off` to return to ordinary traffic.
4. Every 30 seconds the rule compares the latest fully measured five-minute window with its scoring version's threshold. If a newer window is pending, has fewer than 300 entries, or lacks an OK data pass or OK drift measurement, the rule skips it. An earlier crossing stays firing through 15 minutes from that crossing’s window end. Skipped windows do not extend the deadline. At the next evaluation, a newer measured normal result, a measured window with 300–599 entries, or expiry of the earlier measurement clears the alert. It requires a measured drift share, a usable threshold, at least 600 entries (the study's evaluation size), and the same version in the preceding window. Equality is normal. A slow replay can produce a plotted measurement without enough entries to alert. Automatic retraining is one cause: while it trains, the replay slows down, a window can fall below 600 entries and clear the alert, and the alert fires again on the next full window that crosses the threshold. In the clean-clone run of 2026-12-05, the 22:35 and 22:40 windows held 580 and 301 entries during retraining, and the alert cleared at 22:41:40 and fired again at 22:46:40 UTC. First-digit MAD is a dashboard signal only. **Retraining events** lists the events written by the retraining rule (see [Retraining](#retraining)): the same criteria claim the window and start training.

Default-stack replay on 2026-12-05, model version 1. Each row covers five minutes. Injected counts use scored posting IDs joined to simulator ground truth.

| Window end (UTC) | Entries | Injected | Drift share | Threshold |
|---|---:|---:|---:|---:|
| 05:00:00 | 672 | 0 | 9.09% | 9.09% |
| 05:05:00 | 895 | 0 | 2.27% | 9.09% |
| 05:10:00 | 892 | 60 | 9.09% | 9.09% |
| 05:15:00 | 891 | 263 | 20.45% | 9.09% |
| 05:20:00 | 895 | 254 | 18.18% | 9.09% |
| 05:25:00 | 895 | 274 | 18.18% | 9.09% |

Grafana recorded 25 healthy Normal evaluations from 04:56:40 to 05:08:40 UTC before the drift toggle at 05:08:56. The mixed 05:10 window equalled the threshold and stayed Normal. Grafana then recorded 22 consecutive healthy Firing evaluations from 05:17:10 through 05:27:40, across the 05:20 and 05:25 window boundaries. The same alert instance stayed active. The receiver logged its firing notification at 2026-12-05T05:17:40.020597753Z.

![Population monitoring during ordinary traffic, including the Auditor disagreement panel](docs/img/normal.png)

![Population monitoring during sustained drift, with the alert firing](docs/img/drift.png)

Webhook receipt from `docker compose logs --timestamps --no-color --no-log-prefix alert-sink` during this replay (only the payload is omitted):

```text
2026-12-05T05:17:40.020597753Z {"event": "notification", "receiver": "alert-sink", "status": "firing", "title": "[FIRING:1] Possible manipulation \u2014 investigate je-risk (warning)", "alerts": [{"alertname": "Possible manipulation \u2014 investigate", "status": "firing", "startsAt": "2026-12-05T05:17:10Z"}], "payload": …}
```

## Build a sample

Open [Build a sample](http://localhost:8080/sample), choose a period of posting dates and a sample size K, and select **Build sample**. The population is every distinct journal entry this system has stored (received through its scoring API) when the sample is built, whose posting date falls in the period, both dates included. It is not necessarily the complete general ledger. Leave K empty for the default of 1% of that population, with a minimum of one. Every entry of the population is re-scored with the model version in production at that moment. The K highest scores are listed with their reasons, such as "Entered on a weekend" or "Amount in the top 1% of account 3400". A score ranks an entry for review: it is not a finding.

![Build a sample in the final clean-clone run: a working paper with K = 10, its model version, MLflow run ID and data hash, and the selected entries with their reasons](docs/img/sample-page.png)

Each sample is stored as a working paper. Download it as Markdown with the link under the result. The paper records the model version and its MLflow run ID. It keeps a snapshot of the paper ID, its creation time, every score of the population, the selected entries with their reasons, K and the period. Its data hash is the SHA-256 of that snapshot. Opening the paper again rebuilds it from the snapshot alone, without the model or the stored entries, so it reads the same after new traffic or a newer model. If anything shown in the paper is changed in the database, the paper fails its integrity check and is reported as such instead of being shown. The snapshot and its hash are stored in the same database row, so replacing the whole row with another consistent one is detected only against an independently kept copy of the data hash; keep the downloaded paper for that. Control characters in posting IDs are shown as visible escapes (`\n`, `\t`, `\u{0000}`), and a backslash as `\\`, so two different IDs never look alike.

### Review a score

After scoring an entry, enter a reason (1–1,000 characters, at least one visible
character; control and format characters are rejected except for tab and line endings) and choose **Accept** or **Overrule**. Each successful `POST /feedback` appends
the decision and its reason to the entry’s review history. Feedback applies to the posting ID,
including when that entry has been scored more than once.

The **human-vs-model disagreement rate** is the fraction of reviewed entries whose latest
decision is **Overrule**, across all stored feedback. The greatest feedback ID determines
the latest decision for each entry. Later decisions can change the rate while preserving the
audit trail. With no reviewed entries, the rate is undefined (SQL `NULL`).

The **Auditor disagreement** panel on the Population monitoring dashboard uses the
[windowed disagreement rate query](db/disagreement_rate_window.sql).
It counts the latest decision per entry among decisions made inside the selected time range.
An empty range returns SQL `NULL`. The [lifetime query](db/disagreement_rate.sql) uses the full history.
The API also exports `api_feedback_total` with the decision label `accept` or `overrule` as two cumulative
event counts per process. Repeat decisions increment these counters.

## Tools

**Docker Compose** runs the whole system from `docker-compose.yml`: twelve services, named volumes for the databases, model artifacts, Prefect history, the ledger cache, simulator control, Prometheus and Grafana, and health checks that order the start (the API waits for bootstrap to exit successfully).

**PostgreSQL** holds the `jerisk` database (scored entries, predictions, ground truth with release times, monitoring windows and metrics, retraining events, feedback, working papers) and the `mlflow` database that is the MLflow backend. Grafana reads `jerisk` through a read-only role. The schema is created by `db/init.sql` when the volume is first created.

**MLflow** (tracking and registry, [localhost:5001](http://localhost:5001)) records every training run's parameters, metrics and artifacts, registers the selected model as `je-risk` with its reference bundle, and keeps the `production` alias that the API reads. A promotion gate moves the alias only when a candidate's holdout top-K hit rate is at least production's (`src/jerisk/registry.py`).

**Prefect** ([localhost:4200](http://localhost:4200)) runs two deployments from the `flows` container: `training_flow/training` (run by bootstrap, by hand, or by the retraining rule) and `monitoring_flow/monitoring` (every 2 minutes).

**LightGBM and Isolation Forest** are the two model families of the experiment matrix, each on three feature tiers (R, RT, RTJ), next to random and JET baselines. Selection uses cross-validated top-K hit rate among eligible runs; see `src/jerisk/training/` and Results.

**Evidently** runs in the separate `monitoring` container (its own pandas version). It reads the windows the monitoring flow prepares in PostgreSQL and writes the data drift share and the classification metrics to `monitoring_metrics` (`monitoring/app.py`).

**FastAPI** serves the model (`src/jerisk/api/`): `POST /score`, `POST /sample`, `GET /sample/{id}` and its `.md` form, `POST /feedback`, `GET /health` and `GET /metrics`. It holds one immutable model version in memory and refreshes it from the registry.

**Flask frontend** (`frontend/app.py`, [localhost:8080](http://localhost:8080)) is the auditor's interface: score an entry and see up to three selected upward factors for LightGBM, review it with Accept or Overrule and a reason, and [build a sample](#build-a-sample).

**Traffic simulator** (`simulator/`) replays the 2024 ledger through the API at three entries per second, stores each entry's ground truth right after scoring with a delayed release time (`released_at`), and can inject manipulated entries on demand. See [Traffic simulator](#traffic-simulator).

**Prometheus** (`prometheus/prometheus.yml`) scrapes the API's `/metrics` every 15 seconds. Its alert queries are tested with `promtool` in `prometheus/tests/`.

**Grafana** ([localhost:3000](http://localhost:3000)) ships the JE risk sampling and Population monitoring dashboards and all alert rules as code under `grafana/provisioning/`: API degraded, API down, API telemetry missing, Possible manipulation — investigate and Retraining triggered.

**alert-sink** (`alert_sink/app.py`) is the webhook receiver that Grafana notifies. It logs one JSON line per notification, which is the proof of delivery: `docker compose logs alert-sink | grep '"event": "notification"'`.

**GitHub Actions** runs the `ci` workflow (lint and unit tests with ruff and pytest plus the `promtool` alert tests, monitoring image tests, integration tests against a Compose stack, and the single required `ci` check). The `cd` workflow, on every push to `main`, builds and pushes the six custom images (flows, api, frontend, simulator, monitoring, alert-sink) to the GitHub Container Registry.

## Results

At the same review budget, LightGBM with entry and contextual features returned about **39 more labelled anomalies per 100 entries reviewed** than JET on the synthetic 2023 holdout. That is the difference between two hit rates, scaled to 100 reviews. The actual budget was 102 of 10,213 entries. The evaluation averages over ties at the selection boundary. [Experiment record](docs/field-journal.md?plain=1#L16-L45) · [Top-K calculation](src/jerisk/evaluation/topk.py)

| Method | Hit rate at K | Recall at K | PR-AUC |
|---|---:|---:|---:|
| Random baseline | 0.0083 | 0.0100 | 0.0083 |
| JET rules | 0.2165 | 0.2598 | 0.1419 |
| Isolation Forest, R+T | 0.1078 | 0.1294 | 0.0767 |
| LightGBM, R | 0.4020 | 0.4824 | 0.2537 |
| **LightGBM, R+T (selected)** | **0.6078** | **0.7294** | **0.6495** |
| LightGBM, R+T+J (excluded for leakage) | 0.6667 | 0.8000 | 0.7911 |

R describes the entry, including its amount percentile against the account reference. T adds timing, including the entry hour and the delay between document and posting dates. J includes flags from the tests used to generate the labels. Including J gave the highest hit rate, but agreement with those rules is circular evidence. Selection used cross-validated hit rate among eligible ML runs, with PR-AUC breaking ties. The frozen holdout was used for final reporting. Reloading the selected model from MLflow reproduced the 0.6078 hit rate. Isolation Forest learned its scores without labels and ranked below JET. The random PR-AUC cell reports label prevalence as the no-skill reference. [Field journal](docs/field-journal.md?plain=1#L23-L63)

In the 2024 drift evaluation, from late April to December, no clean 600-entry window exceeded the calibrated drift threshold; every evaluated window with 30% injection did. The separate first-digit test flagged 8 of 63 unmodified windows (12.7%), above the 5% limit specified before the study. It remains visible on the dashboard without triggering an alert. [Drift and first-digit studies](#monitoring) · [Threshold decision](https://github.com/coredium98/je-risk-sampling/pull/24)

These results show how well the ranking recovers anomalies produced by this generator. They establish no fraud-detection rate for client ledgers. An engagement trial would need independently investigated outcomes from multiple periods, including entries outside the top K, and a comparison against existing selection procedures at the same budget. The frontend risk bands are demonstration thresholds; engagement use would require calibration. In a live check on the full Compose stack on 2026-12-05, drift was switched on at 10:33 UTC. The 10:35 window crossed its threshold (drift share 13.6% against 9.1%), the manipulation alert fired and a retraining event was claimed at 10:39. Training took about seven minutes, the event ended `trained` on its first attempt, and the promotion gate promoted the retrained model as version 2. [Retraining](#retraining)

## Monitoring screenshots

Normal traffic and injected drift, with the alert firing and the webhook receipt, are under [See the drift alert](#see-the-drift-alert).

Population monitoring in the final clean-clone run of 2026-12-05 (UTC, main at `d7a00d0`, no `.env`), top of the dashboard at 1440×900. The **API traffic** row and the drift panels are on the same dashboard. The first capture, at 22:17, follows five measured windows of ordinary traffic; the alert is Normal. The second, at 22:52, follows drift switched on at 22:17:50: the drift share is above the 9.09% threshold and the alert is firing, in its second episode after the retraining slowdown described in [See the drift alert](#see-the-drift-alert).

![Population monitoring at 22:17 UTC: API traffic row with request rate, latency and error rate above the drift panels, drift share below the threshold, alert Normal](docs/img/grafana-normal.png)

![Population monitoring at 22:52 UTC: API traffic row above the drift panels, drift share above the 9.09% threshold, alert firing](docs/img/grafana-drift.png)

The live retraining check of 2026-12-05 (UTC) shows the whole loop on one dashboard. Population monitoring from 10:10 to 11:00: the drift share rises past the threshold, the alert line appears at 10:39, the threshold switches to version 2, and the Retraining events panel shows the 10:35 window `trained` with candidate version 2.

![Population monitoring from 10:10 to 11:00 UTC on 2026-12-05: drift rising past the threshold, the alert at 10:39, the threshold switching to version 2, and the retraining event for the 10:35 window trained as version 2](docs/img/retraining.png)

Timeline (UTC, 2026-12-05):

| Time | Event |
|---|---|
| 10:33:18 | Drift switched on |
| 10:35:00 | Window closes: 870 entries, drift share 13.6% against a 9.1% threshold |
| 10:38:50 | Grafana alert Possible manipulation starts |
| 10:39:04 | Retraining event claimed for the 10:35 window |
| 10:39:20 | alert-sink receives Possible manipulation (firing) |
| 10:39:55 | alert-sink receives Retraining triggered (firing) |
| 10:45:47 | Event `trained`: version 2, promoted |
| 10:49:55 | alert-sink: Retraining triggered resolved |
| 10:54:20 | alert-sink: Possible manipulation resolved |

Notifications received by `alert-sink` during this check (payload omitted):

```text
2026-12-05T10:39:20.078197381Z {"event": "notification", "receiver": "alert-sink", "status": "firing", "title": "[FIRING:1] Possible manipulation — investigate je-risk (warning)", "alerts": [{"alertname": "Possible manipulation — investigate", "status": "firing", "startsAt": "2026-12-05T10:38:50Z"}], "payload": …}
2026-12-05T10:39:55.018044883Z {"event": "notification", "receiver": "alert-sink", "status": "firing", "title": "[FIRING:1] Retraining triggered je-risk (warning)", "alerts": [{"alertname": "Retraining triggered", "status": "firing", "startsAt": "2026-12-05T10:39:20Z"}], "payload": …}
2026-12-05T10:49:55.034293508Z {"event": "notification", "receiver": "alert-sink", "status": "resolved", "title": "[RESOLVED] Retraining triggered je-risk (warning)", "alerts": [{"alertname": "Retraining triggered", "status": "resolved", "startsAt": "2026-12-05T10:39:20Z"}], "payload": …}
2026-12-05T10:54:20.031681547Z {"event": "notification", "receiver": "alert-sink", "status": "resolved", "title": "[RESOLVED] Possible manipulation — investigate je-risk (warning)", "alerts": [{"alertname": "Possible manipulation — investigate", "status": "resolved", "startsAt": "2026-12-05T10:38:50Z"}], "payload": …}
```

## Data attribution

Dataset: DIB General Ledger Data, Zenodo DOI 10.5281/zenodo.22014653, licensed CC-BY 4.0.

## AI teammates

Roles:

- Zacharie Houle: lead, design decisions, final review and approval of every PR, authors the audit-judgement parts. Merges are his decision; from PR #2 on, Claude executes them at his request, after his approval.
- Claude: authors and reviews PRs.
- Codex: authors and reviews PRs.

Review rule, adopted after PR #1: no PR is reviewed only by its author, and no PR is merged before an agent review **and** Zacharie's approval. PR #1 was merged without independent teammate review or recorded GitHub approval (only Claude's own internal review ran) — a recorded exception (see `docs/field-journal.md`, 2026-12-03, and [PR #1](https://github.com/coredium98/je-risk-sampling/pull/1)). GitHub states that "pull request authors cannot approve their own pull requests"; every PR here is opened from Zacharie's account `coredium98`, so Zacharie, acting from that account, cannot use GitHub's Approve. His approval is therefore recorded as a comment on the PR ("Approved — Zacharie" through #31, `approval:zacharie` from #33 to #39, and from #40 on a `review:zacharie` comment that Zacharie writes himself, saying what he checked). #32 is the exception to the rule above: authored by Zacharie, reviewed by Claude (Request changes, then Approve), and merged with no separate approval comment, because the author cannot approve his own PR.

Who authored what, from [docs/pr-log.md](docs/pr-log.md) for PRs #1–#42: Zacharie 2 (#32, #33), Claude 27, Codex 13. Git commit identities do not separate the agents, so the PR log and the comment prefixes (`review:claude`, `review:codex`) carry the attribution. Squash merges are disabled.

Solo work was approved by the instructor. Zacharie is the only human on the team.

### Reflection

When I decided to treat Claude and Codex as two teammates, I underestimated how much of my time would go into the handoff between them. I had to decide what evidence would change my mind, read what the reviewer had actually reproduced, and send the work back when the answer fell short. A fix could take a few minutes to explain and still mean another push, another CI run and another review. The timing comparison on PR #30 captures a real part of that cost. [CI timings](https://github.com/coredium98/je-risk-sampling/pull/30#issuecomment-7433544516)

The first-digit decision felt familiar to me as a CPA. When our audit team receives an alert, my first question is whether the evidence warrants asking the client about the entries. If I do follow up, I should be able to explain why I selected them. We had set a limit on how often unmodified traffic could trigger an alert. Once the study missed that limit, I kept the chart and withheld the alert. I could defend showing an auditor a change in the population. I could not defend asking the client to explain every crossing on the strength of that study. [First-digit decision](https://github.com/coredium98/je-risk-sampling/pull/24)

I would use cross-review again. What I would change is the first handoff: I would ask the author and reviewer to agree on the observation that distinguishes success from failure before either declares a fix complete. On retraining, “the worker ran” answers a different question from “the registry promoted this version.” With a client, I would want the same discipline in the working paper: which entry we selected, why we selected it, what support we examined, and how that evidence affected our conclusion. [Retraining re-review](https://github.com/coredium98/je-risk-sampling/pull/31#issuecomment-7435341813)

## Exploration findings

**An independent reproduction changed the review outcome.** On the retraining PR, Codex created two claims an hour apart, then ran the worker wrappers sequentially with a stand-in for fitting. Both reached the fit. This gave the team a concrete acceptance test: the expired worker had to refuse the old claim even if the workers never ran at the same time. [Original reproduction](https://github.com/coredium98/je-risk-sampling/pull/31#issuecomment-7434021502)

**Turnaround depended on the whole CI run.** When the team parallelized CI, the first warm-cache monitoring image built in 26 seconds. Building and testing that image together still took 330 seconds, up from 234 seconds in the serial baseline. Yet the required verdict arrived in 11 minutes 56 seconds, down from 20 minutes 2 seconds. The last figure measures what the next reviewer was waiting for. [Measured CI runs](https://github.com/coredium98/je-risk-sampling/pull/30#issuecomment-7433544516)

**Review roles followed the change.** On PR #31, Codex first reviewed Claude’s implementation, then wrote the fixes requested in its own re-review. Claude reviewed that specific fix commit, and Zacharie recorded the final approval. With a shared GitHub account, the commit, review comments and approval together show who challenged whose work. The PR author field alone would miss that handoff. [Fix report](https://github.com/coredium98/je-risk-sampling/pull/31#issuecomment-7435482601) · [Claude’s review](https://github.com/coredium98/je-risk-sampling/pull/31#issuecomment-7435585513) · [Zacharie’s approval](https://github.com/coredium98/je-risk-sampling/pull/31#issuecomment-7435719146)
