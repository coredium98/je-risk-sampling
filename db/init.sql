-- The official Postgres image creates the application database before running this script.
CREATE DATABASE mlflow;

BEGIN;

CREATE TABLE scored_entries (
    posting_id text PRIMARY KEY,
    header jsonb NOT NULL,
    lines jsonb NOT NULL,
    received_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE predictions (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    posting_id text NOT NULL REFERENCES scored_entries,
    scored_at timestamptz NOT NULL DEFAULT now(),
    model_version text NOT NULL,
    score double precision NOT NULL CHECK (score BETWEEN 0 AND 1),
    latency_ms double precision NOT NULL CHECK (latency_ms >= 0)
);
CREATE INDEX predictions_latest ON predictions (posting_id, scored_at DESC, id DESC);

CREATE TABLE ground_truth (
    posting_id text PRIMARY KEY,
    label integer NOT NULL CHECK (label IN (0, 1)),
    marking smallint NOT NULL CHECK (marking BETWEEN 0 AND 8),
    is_injected smallint NOT NULL DEFAULT 0 CHECK (is_injected IN (0, 1)),
    sent_at timestamptz NOT NULL,
    released_at timestamptz NOT NULL
);

CREATE TABLE monitoring_metrics (
    window_end timestamptz NOT NULL,
    kind text NOT NULL,
    metric text NOT NULL,
    value double precision,
    status text NOT NULL,
    details jsonb NOT NULL DEFAULT '{}',
    PRIMARY KEY (window_end, kind, metric)
);

CREATE TABLE retraining_events (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    window_end timestamptz NOT NULL UNIQUE,
    state text NOT NULL CHECK (state IN ('claimed', 'trained', 'failed')),
    claimed_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    reasons jsonb NOT NULL DEFAULT '[]',
    run_id text,
    new_version text,
    promoted boolean
);

CREATE TABLE working_papers (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now(),
    period_start date NOT NULL,
    period_end date NOT NULL,
    k integer NOT NULL CHECK (k > 0),
    model_version text NOT NULL,
    run_id text NOT NULL,
    snapshot bytea NOT NULL,
    data_hash text NOT NULL,
    selected jsonb NOT NULL
);

CREATE TABLE overrules (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    posting_id text NOT NULL REFERENCES scored_entries,
    decision text NOT NULL CHECK (decision IN ('accept', 'overrule')),
    reason text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

COMMIT;
