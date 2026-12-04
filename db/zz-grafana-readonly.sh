#!/usr/bin/env bash
# Read-only Postgres role for Grafana's PostgreSQL data source.
#
# Runs once, at database initialisation, after init.sql. The Postgres image runs
# /docker-entrypoint-initdb.d scripts in name order under the en_US.utf8 locale, which ignores
# punctuation at first level: a name like "init-grafana-ro.sh" would sort before "init.sql"
# ("initg..." < "inits..."). "zz-" sorts last under both locale and byte order.
# Credentials: GRAFANA_PG_USER / GRAFANA_PG_PASSWORD (dev defaults in docker-compose.yml).
# The role can read every table of the jerisk database, including tables the owner creates
# later (default privileges), and cannot write, create objects (temporary tables included)
# or connect to mlflow.
set -euo pipefail

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
    -v owner="$POSTGRES_USER" \
    -v db="$POSTGRES_DB" \
    -v ro_user="$GRAFANA_PG_USER" \
    -v ro_password="$GRAFANA_PG_PASSWORD" <<'EOSQL'
CREATE ROLE :"ro_user" LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT
    PASSWORD :'ro_password';
GRANT CONNECT ON DATABASE :"db" TO :"ro_user";
GRANT USAGE ON SCHEMA public TO :"ro_user";
GRANT SELECT ON ALL TABLES IN SCHEMA public TO :"ro_user";
ALTER DEFAULT PRIVILEGES FOR ROLE :"owner" IN SCHEMA public
    GRANT SELECT ON TABLES TO :"ro_user";
-- MLflow's database: only its owner (the superuser) connects to it.
REVOKE CONNECT ON DATABASE mlflow FROM PUBLIC;
-- No temporary tables in jerisk for non-owner roles (PUBLIC has TEMPORARY by default).
REVOKE TEMPORARY ON DATABASE :"db" FROM PUBLIC;
EOSQL
