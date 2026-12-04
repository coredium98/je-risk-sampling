# Journal Entry Risk Sampling

The goal: an MLOps system that will score journal entries for audit risk, build reproducible risk-based samples, and monitor the population, because in audit, drift is the finding. Built for INSY 684 by Zacharie Houle with two AI agents as declared teammates. **Status: in progress** — the Compose stack trains, registers and smoke-tests a model, and serves it through the scoring API and the frontend, which also builds reproducible risk-based samples (working papers). The traffic simulator replays the 2024 ledger through the API. Monitoring computes drift, first-digit and performance metrics per window; the dashboards and alerts are planned.

## Problem

_To be completed._

## Architecture

Target architecture from the approved design; it is re-checked against what `docker compose up` actually
starts before the final submission. Numbered arrows trace a user's request from the frontend to the model.

```mermaid
flowchart LR
    subgraph ingest["Data and training"]
        zenodo[("Zenodo<br/>DIB ledger CSV")]
        train["Prefect training_flow<br/>download, validate, features,<br/>experiments, select, register"]
    end
    subgraph registry["Model management"]
        mlflow["MLflow tracking server<br/>runs, params, metrics, artifacts"]
        reg[("MLflow registry<br/>je-risk @production<br/>+ reference bundle")]
    end
    subgraph serving["Serving"]
        user(("Auditor"))
        fe["Frontend<br/>score form, Build a sample"]
        subgraph apibox["Model API FastAPI"]
            api["/score /sample /health /metrics"]
            model["Loaded model<br/>immutable version in memory"]
        end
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
    train -->|log runs and model artifacts| mlflow
    mlflow -->|selected run's model artifact| reg
    train -->|register + promote| reg
    reg -->|alias resolved, version loaded at start and on refresh| model
    user -->|1 submit entry| fe
    fe -->|2 POST /score| api
    api -->|3 predict| model
    model -->|4 score| api
    api -->|5 score + band| fe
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

How to read it: [docs/architecture.md](docs/architecture.md).

## Setup

Run `docker compose up -d` from a clean clone. An `.env` file is optional. The first start downloads and verifies the DIB ledger, runs the training matrix through Prefect, promotes the first model and scores three fixture entries. Follow progress with `docker compose logs -f flows bootstrap`. The bootstrap container exits successfully after printing `je-risk v1 promoted; smoke score ok`.

Allow **15–30 minutes for the first start** because it trains the full matrix with `TRAINING_TRIALS=20` (20 trials per model family and feature tier). On macOS Docker Desktop, the clean-clone run at `fc94c10` took **29 min 43 s** from starting Compose with empty volumes through the image build, 20 trials per family/tier, promotion and bootstrap exit. Later starts reuse a production model with a matching code digest. If the digest differs, bootstrap runs the training deployment once and checks the resulting production version before scoring.

Once bootstrap has exited, the model API starts and the [frontend](http://localhost:8080) scores an entry typed in its form (posting dates in the audited period 2023–2024). The [API](http://localhost:8000/docs) serves `POST /score`, `POST /sample`, `GET /sample/{id}`, `GET /sample/{id}.md`, `GET /health` and `GET /metrics`; it picks up a newly promoted model within 60 seconds.

### Build a sample

Open [Build a sample](http://localhost:8080/sample), choose a period of posting dates and a sample size K, and select **Build sample**. The population is every distinct journal entry this system has stored (received through its scoring API) when the sample is built, whose posting date falls in the period, both dates included. It is not necessarily the complete general ledger. Leave K empty for the default of 1% of that population, with a minimum of one. Every entry of the population is re-scored with the model version in production at that moment. The K highest scores are listed with their reasons, such as "Entered on a weekend" or "Amount in the top 1% of account 3400". A score ranks an entry for review: it is not a finding.

Each sample is stored as a working paper. Download it as Markdown with the link under the result. The paper records the model version and its MLflow run ID. It keeps a snapshot of the paper ID, its creation time, every score of the population, the selected entries with their reasons, K and the period. Its data hash is the SHA-256 of that snapshot. Opening the paper again rebuilds it from the snapshot alone, without the model or the stored entries, so it reads the same after new traffic or a newer model. If anything shown in the paper is changed in the database, the paper fails its integrity check and is reported as such instead of being shown. The snapshot and its hash are stored in the same database row, so replacing the whole row with another consistent one is detected only against an independently kept copy of the data hash; keep the downloaded paper for that. Control characters in posting IDs are shown as visible escapes (`\n`, `\t`, `\u{0000}`), and a backslash as `\\`, so two different IDs never look alike.

Open [Prefect](http://localhost:4200) and select **Deployments → training → Run** to train again. In [MLflow](http://localhost:5001), select **Model training → je-risk-sampling → Runs**. MLflow listens on port 5000 inside Compose. Its host port defaults to 5001. See [.env.example](.env.example) for port and trial-budget overrides.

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

LightGBM on macOS needs the OpenMP runtime: `brew install libomp`. Linux and the Docker images do not.

The training flow (`python -m jerisk.training.flow --register`) is a Prefect flow. Without a Prefect server it starts a temporary one whose database lives in `PREFECT_HOME` (default `~/.prefect`, shared by every Prefect project on the machine). Set a per-project home to keep it separate, for example `PREFECT_HOME=$PWD/.prefect-local python -m jerisk.training.flow --register` (`.prefect-local/` is git-ignored). The tests always use a temporary `PREFECT_HOME`.

## Teardown

Run `docker compose down` to stop the stack and preserve its data. Adding `-v` removes the project volumes, including both databases, model artifacts, Prefect history and the downloaded ledger.

## Tools

_To be completed._

## Results

_To be completed._

## Monitoring screenshots

_To be completed._

## AI teammates

Roles:

- Zacharie Houle: lead, design decisions, final review and approval of every PR, authors the audit-judgement parts. Merges are his decision; from PR #2 on, Claude executes them at his request, after his approval.
- Claude: authors and reviews PRs.
- Codex: authors and reviews PRs.

Review rule, adopted after PR #1: no PR is reviewed only by its author, and no PR is merged before an agent review **and** Zacharie's approval. PR #1 was merged without independent teammate review or recorded GitHub approval (only Claude's own internal review ran) — a recorded exception (see `docs/field-journal.md`, 2026-12-03, and [PR #1](https://github.com/coredium98/je-risk-sampling/pull/1)). GitHub states that "pull request authors cannot approve their own pull requests"; every PR here is opened from Zacharie's account `coredium98`, so Zacharie, acting from that account, cannot use GitHub's Approve. His approval is recorded as his own comment ("Approved — Zacharie") on the PR. Squash merges are disabled.

Solo work was approved by the instructor. Zacharie is the only human on the team.

## Data attribution

_To be completed._ Dataset: DIB General Ledger Data, Zenodo DOI 10.5281/zenodo.22014653, licensed CC-BY 4.0.

### Traffic simulator

Start the default stack with `docker compose up -d`. Once the API is healthy,
the simulator replays the 2024 ledger once in posting-date order. At the default
rate it sends two entries per second. Only scoring fields reach the API. After a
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

Drift is off by default. When enabled, synthetic entries make up approximately
30% of the scheduled population. The fixed seed keeps injected IDs and contents
stable across restarts. For rows with `is_injected=1`, markings 1–4 identify
fabricated amounts, round amounts, duplicates under new IDs, and after-hours
entries by a new user, respectively. Original entries keep their DIB markings.

Switch drift during replay with
`docker compose exec simulator sh -c 'echo on > /control/drift'`. Write `off`
to the same file to disable injection. The simulator checks it every minute.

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
is `unavailable` on its own, with a reason code. A whole window that cannot be measured for good (model version missing, code digest mismatch, …) is
written as `unavailable` with a reason code, and monitoring moves on. Training runs one at a
time and never holds monitoring up.

The `monitoring` container runs Evidently 0.7.23 on pandas 2. Evidently does not support
pandas 3 yet ([evidently#1974](https://github.com/evidentlyai/evidently/issues/1974)), so it
is kept apart from the rest of the code. Every `MONITORING_INTERVAL_SEC` (default 120) it
reads the prepared windows and writes these metrics to `monitoring_metrics`:

- the drift share (`DataDriftPreset`, the window against the model version's 2023 reference
  features);
- precision and recall of `score >= 0.5` against the released labels.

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

The first-digit test is recorded for each window and available for the Task 10 dashboard,
but it does not raise alerts. For each model version the `flows` container stores its
threshold in `monitoring_thresholds` (metric `digit_mad`, `alerts = false`), with the same
calibration as the model's registry record: 200 random windows of 300 label-0 entries from
the 2023 holdout's calibration half, 0.99 quantile. The record in the registry bundle is left
as it is. Each window's digit status (pass or fail) is compared against the stored row. When
that calibration cannot be computed, only the digit status is unavailable
(`threshold_unavailable`); the window keeps its drift and performance passes.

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

The monitoring tables are created by `db/init.sql`, and Postgres runs that script only when
its volume is created. On a stack started before monitoring was added, run
`docker compose down -v` once to recreate the volumes. This deletes the databases and the
downloaded ledger, and the next start trains again. Until then the `monitoring` service keeps
restarting.

A volume created with the first monitoring schema (#20) lacks the `alerts` column of
`monitoring_thresholds`. To keep its audit history instead of recreating it, add the column
once before starting the new images; every existing row is a drift-share threshold, which
alerts. In `docker compose exec postgres psql -U jerisk -d jerisk`:

```sql
ALTER TABLE monitoring_thresholds ADD COLUMN alerts boolean NOT NULL DEFAULT true;
ALTER TABLE monitoring_thresholds ALTER COLUMN alerts DROP DEFAULT;
```
