#!/usr/bin/env bash
# Read-only Postgres role for Grafana's PostgreSQL data source.
#
# Runs once, at database initialisation, after init.sql. The Postgres image runs
# /docker-entrypoint-initdb.d scripts in name order under the en_US.utf8 locale, which ignores
# punctuation at first level: a name like "init-grafana-ro.sh" would sort before "init.sql"
# ("initg..." < "inits..."). "zz-" sorts last under both locale and byte order.
# Credentials: GRAFANA_PG_USER / GRAFANA_PG_PASSWORD (dev defaults in docker-compose.yml).
# The role can read every table of the jerisk database, including tables the owner creates
# later (default privileges), and cannot write, create objects (temporary tables and large
# objects included) or connect to any other database (mlflow, postgres, template1).
# The revokes from PUBLIC also apply to roles created later; the owner is the superuser, which
# they do not restrict. Nothing in the project uses large objects.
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
REVOKE CONNECT, TEMPORARY ON DATABASE mlflow FROM PUBLIC;
-- No temporary tables in jerisk for non-owner roles (PUBLIC has TEMPORARY by default).
REVOKE TEMPORARY ON DATABASE :"db" FROM PUBLIC;
-- PUBLIC can connect to the maintenance databases, and create temporary tables there, by
-- default. (template0 does not accept connections.)
REVOKE CONNECT, TEMPORARY ON DATABASE postgres FROM PUBLIC;
REVOKE CONNECT, TEMPORARY ON DATABASE template1 FROM PUBLIC;
-- PUBLIC can execute the large-object functions by default, so any login could create and
-- write large objects in jerisk. Revoke the ones that create, write or delete one.
-- (Function privileges are per database: this applies to jerisk.)
REVOKE EXECUTE ON FUNCTION
    lo_creat(integer), lo_create(oid), lo_from_bytea(oid, bytea), lo_import(text),
    lo_import(text, oid), lo_open(oid, integer), lo_put(oid, bigint, bytea),
    lowrite(integer, bytea), lo_truncate(integer, integer), lo_truncate64(integer, bigint),
    lo_unlink(oid)
    FROM PUBLIC;
EOSQL
