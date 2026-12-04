"""Grafana's read-only Postgres role, as created by ``db/zz-grafana-readonly.sh``: effective
privileges, not only the grants the script writes (PR #23 review, finding 3).

Run with the CI stack up (``docker compose -f docker-compose.ci.yml up -d --wait``), which runs
the script at database initialisation, then ``pytest -m integration``.
"""

import os

import psycopg
import pytest
import sqlalchemy as sa

pytestmark = pytest.mark.integration

HOST = "localhost"
PORT = int(os.environ.get("POSTGRES_PORT", "5432"))
OWNER = os.environ.get("POSTGRES_USER", "jerisk")
OWNER_PASSWORD = os.environ.get("POSTGRES_PASSWORD", "jerisk-dev")
RO_USER = os.environ.get("GRAFANA_PG_USER", "grafana_ro")
RO_PASSWORD = os.environ.get("GRAFANA_PG_PASSWORD", "grafana-ro-dev")

# Every large-object function that creates, writes or deletes one (PostgreSQL 16).
LARGE_OBJECT_WRITERS = [
    "lo_creat(integer)",
    "lo_create(oid)",
    "lo_from_bytea(oid, bytea)",
    "lo_import(text)",
    "lo_import(text, oid)",
    "lo_open(oid, integer)",
    "lo_put(oid, bigint, bytea)",
    "lowrite(integer, bytea)",
    "lo_truncate(integer, integer)",
    "lo_truncate64(integer, bigint)",
    "lo_unlink(oid)",
]


@pytest.fixture(scope="module")
def owner():
    url = sa.URL.create(
        "postgresql+psycopg",
        username=OWNER,
        password=OWNER_PASSWORD,
        host=HOST,
        port=PORT,
        database="jerisk",
    )
    engine = sa.create_engine(url)
    with engine.connect() as connection:
        yield connection
    engine.dispose()


def connect_as_grafana(database: str) -> psycopg.Connection:
    return psycopg.connect(
        host=HOST, port=PORT, user=RO_USER, password=RO_PASSWORD, dbname=database
    )


def has(owner, function: str, *args) -> bool:
    params = {f"a{i}": arg for i, arg in enumerate(args)}
    placeholders = ", ".join(f":a{i}" for i in range(len(args)))
    return owner.execute(sa.text(f"SELECT {function}({placeholders})"), params).scalar_one()


@pytest.mark.parametrize(
    ("database", "privilege", "expected"),
    [
        ("jerisk", "CONNECT", True),
        ("jerisk", "TEMPORARY", False),
        ("jerisk", "CREATE", False),
        ("mlflow", "CONNECT", False),
        ("mlflow", "TEMPORARY", False),
        ("postgres", "CONNECT", False),
        ("postgres", "TEMPORARY", False),
        ("template1", "CONNECT", False),
        ("template1", "TEMPORARY", False),
    ],
)
def test_database_privileges(owner, database, privilege, expected):
    assert has(owner, "has_database_privilege", RO_USER, database, privilege) is expected


@pytest.mark.parametrize("function", LARGE_OBJECT_WRITERS)
def test_large_object_writers_are_not_executable(owner, function):
    assert has(owner, "has_function_privilege", RO_USER, function, "EXECUTE") is False


@pytest.mark.parametrize("table", ["scored_entries", "predictions", "ground_truth"])
def test_tables_are_readable_not_writable(owner, table):
    assert has(owner, "has_table_privilege", RO_USER, f"public.{table}", "SELECT") is True
    for privilege in ("INSERT", "UPDATE", "DELETE", "TRUNCATE"):
        assert has(owner, "has_table_privilege", RO_USER, f"public.{table}", privilege) is False
    assert has(owner, "has_schema_privilege", RO_USER, "public", "CREATE") is False


def test_role_reads_jerisk():
    with connect_as_grafana("jerisk") as conn:
        assert conn.execute("SELECT count(*) FROM predictions").fetchone()[0] >= 0


def test_role_cannot_create_a_large_object():
    with (
        connect_as_grafana("jerisk") as conn,
        pytest.raises(psycopg.errors.InsufficientPrivilege),
    ):
        conn.execute("SELECT lo_from_bytea(0, 'x'::bytea)")


@pytest.mark.parametrize("database", ["postgres", "template1", "mlflow"])
def test_role_cannot_connect_to_other_databases(database):
    with pytest.raises(psycopg.OperationalError, match="permission denied"):
        connect_as_grafana(database).close()
