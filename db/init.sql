-- Schema of the jerisk application database (plan Task 5).
-- Postgres runs this once, on the first start of an empty data volume
-- (/docker-entrypoint-initdb.d), connected to POSTGRES_DB (jerisk).
-- overrules(...) (Task 14, extra) is not specified yet and is left to that task.

-- MLflow's backend store lives in its own database on the same server.
CREATE DATABASE mlflow;

-- One row per posting_id: the first raw entry received. header and lines are written in one
-- transaction and together hold exactly the TRAINING_COLUMNS fields
-- (header: posting_id, posting_date, document_date, entered_date, user, text;
--  lines: gl_account, amount, cd_flag, tax_rate).
CREATE TABLE scored_entries (
    posting_id  text PRIMARY KEY,
    header      jsonb NOT NULL,
    lines       jsonb NOT NULL,
    received_at timestamptz NOT NULL DEFAULT now()
);

-- One row per scoring; re-scoring a posting_id adds a row. Monitoring uses the latest one.
CREATE TABLE predictions (
    id            bigserial PRIMARY KEY,
    posting_id    text NOT NULL REFERENCES scored_entries (posting_id),
    scored_at     timestamptz NOT NULL DEFAULT now(),
    model_version text NOT NULL,
    score         double precision NOT NULL CHECK (score BETWEEN 0 AND 1),
    latency_ms    double precision NOT NULL CHECK (latency_ms >= 0)
);
CREATE INDEX predictions_posting_id_scored_at ON predictions (posting_id, scored_at DESC);

-- Audit outcome of a sent entry, usable only once released_at has passed ("fieldwork completed").
CREATE TABLE ground_truth (
    posting_id  text PRIMARY KEY,
    label       smallint NOT NULL CHECK (label IN (0, 1)),
    marking     smallint NOT NULL CHECK (marking BETWEEN 0 AND 8),
    is_injected smallint NOT NULL DEFAULT 0 CHECK (is_injected IN (0, 1)),
    sent_at     timestamptz NOT NULL,
    released_at timestamptz NOT NULL
);

CREATE TABLE monitoring_metrics (
    window_end timestamptz NOT NULL,
    kind       text NOT NULL,
    metric     text NOT NULL,
    value      double precision,
    status     text NOT NULL,
    details    jsonb
);
CREATE INDEX monitoring_metrics_window_end ON monitoring_metrics (window_end);

CREATE TABLE retraining_events (
    id          bigserial PRIMARY KEY,
    window_end  timestamptz NOT NULL UNIQUE,
    state       text NOT NULL CHECK (state IN ('claimed', 'trained', 'failed')),
    claimed_at  timestamptz NOT NULL,
    finished_at timestamptz,
    reasons     text,
    run_id      text,
    new_version text,
    promoted    boolean
);

CREATE TABLE working_papers (
    id            bigserial PRIMARY KEY,
    created_at    timestamptz NOT NULL DEFAULT now(),
    period_start  date NOT NULL,
    period_end    date NOT NULL,
    k             integer NOT NULL CHECK (k > 0),
    model_version text NOT NULL,
    run_id        text NOT NULL,
    snapshot      bytea NOT NULL,
    data_hash     text NOT NULL,
    selected      jsonb NOT NULL
);
