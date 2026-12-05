"""Run the provisioned drift alert SQL on PostgreSQL, with session-local window history."""

import os
from pathlib import Path

import psycopg
import pytest
import yaml

pytestmark = pytest.mark.integration


def test_drift_alert_uses_only_the_last_full_eligible_window():
    path = Path(__file__).resolve().parents[1] / "grafana/provisioning/alerting/alerts.yml"
    groups = yaml.safe_load(path.read_text())["groups"]
    rule = next(r for g in groups for r in g["rules"] if r["uid"] == "population-drift")
    sql = rule["data"][0]["model"]["rawSql"]
    with psycopg.connect(
        host="localhost",
        port=os.getenv("POSTGRES_PORT", "5432"),
        dbname="jerisk",
        user=os.getenv("POSTGRES_USER", "jerisk"),
        password=os.getenv("POSTGRES_PASSWORD", "jerisk-dev"),
    ) as conn:
        for table in ("monitoring_passes", "monitoring_metrics", "monitoring_thresholds"):
            conn.execute(f"CREATE TEMP TABLE {table} AS TABLE public.{table} WITH NO DATA")

        def crossed():
            return conn.execute(sql).fetchone()[0]

        assert crossed() == 0
        end = conn.execute(
            "SELECT date_bin('5 minutes', now(), timestamptz '2000-01-01 UTC')"
        ).fetchone()[0]
        conn.execute(
            """INSERT INTO monitoring_passes (window_end, kind, status, n_entries, model_version)
               VALUES (%s, 'data', 'ok', 600, '7')""",
            (end,),
        )
        conn.execute(
            """INSERT INTO monitoring_metrics (window_end, kind, metric, status, value)
               VALUES (%s, 'drift', 'drift_share', 'ok', 0.25)""",
            (end,),
        )
        conn.execute(
            """INSERT INTO monitoring_thresholds (model_version, metric, status, value)
               VALUES ('7', 'drift_share', 'ok', 0.1)"""
        )
        assert crossed() == 0  # first window seen under this version
        conn.execute(
            """INSERT INTO monitoring_passes (window_end, kind, status, n_entries, model_version)
               VALUES (%s::timestamptz - interval '5 minutes', 'data', 'ok', 600, '7')""",
            (end,),
        )
        assert crossed() == 1
        cases = (
            "UPDATE monitoring_passes SET n_entries = 599",
            "UPDATE monitoring_passes SET model_version = '8' WHERE window_end < (SELECT max(window_end) FROM monitoring_passes)",
            "UPDATE monitoring_passes SET window_end = window_end - interval '5 minutes' WHERE window_end < (SELECT max(window_end) FROM monitoring_passes)",
            "UPDATE monitoring_passes SET status = 'insufficient_data'",
            "UPDATE monitoring_passes SET status = 'unavailable'",
            "UPDATE monitoring_metrics SET kind = 'classification'",
            "UPDATE monitoring_passes SET window_end = window_end - interval '10 minutes'",
            "UPDATE monitoring_metrics SET status = 'unavailable'",
            "DELETE FROM monitoring_metrics",
            "UPDATE monitoring_metrics SET value = 0.1",
            "UPDATE monitoring_metrics SET value = NULL",
            "UPDATE monitoring_thresholds SET status = 'unavailable'",
            "UPDATE monitoring_thresholds SET metric = 'digit_mad'",
            "UPDATE monitoring_thresholds SET model_version = '8'",
            "DELETE FROM monitoring_thresholds",
        )
        for change in cases:
            with conn.transaction(force_rollback=True):
                conn.execute(change)
                assert crossed() == 0, change

        # Match every join so only the reserved-version predicate can reject this row.
        with conn.transaction(force_rollback=True):
            conn.execute("UPDATE monitoring_passes SET model_version = 'unknown'")
            conn.execute("UPDATE monitoring_thresholds SET model_version = 'unknown'")
            assert crossed() == 0

        # Move the complete history together, keeping joins and the five-minute spacing.
        for age, expected in (("15 minutes", 1), ("15 minutes 1 second", 0)):
            with conn.transaction(force_rollback=True):
                for table in ("monitoring_passes", "monitoring_metrics"):
                    conn.execute(
                        f"UPDATE {table} SET window_end = window_end + (now() - %s) - %s::interval",
                        (end, age),
                    )
                assert crossed() == expected

        # A newer prepared pass can wait for Evidently while the previous crossing stays active.
        with conn.transaction(force_rollback=True):
            for table in ("monitoring_passes", "monitoring_metrics"):
                conn.execute(f"UPDATE {table} SET window_end = window_end - interval '5 minutes'")
            conn.execute(
                """INSERT INTO monitoring_passes (window_end, kind, status, n_entries, model_version)
                   VALUES (%s, 'data', 'ok', 600, '7')""",
                (end,),
            )
            assert crossed() == 1
            conn.execute(
                """INSERT INTO monitoring_metrics (window_end, kind, metric, status, value)
                   VALUES (%s, 'drift', 'drift_share', 'ok', 0.1)""",
                (end,),
            )
            assert crossed() == 0  # the older crossing cannot mask the newer normal measurement
            conn.execute("UPDATE monitoring_metrics SET value = 0.25 WHERE window_end = %s", (end,))
            conn.execute(
                "UPDATE monitoring_passes SET n_entries = 599 WHERE window_end = %s", (end,)
            )
            assert crossed() == 0  # apply the size guard to the latest measured window

        # PR #20 has no policy column. PR #24 supplies one on each threshold.
        conn.execute("ALTER TABLE monitoring_thresholds ADD COLUMN IF NOT EXISTS alerts boolean")
        conn.execute("UPDATE monitoring_thresholds SET alerts = false")
        assert crossed() == 0
        conn.execute("UPDATE monitoring_thresholds SET alerts = true")
        assert crossed() == 1
