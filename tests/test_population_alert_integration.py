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
            """INSERT INTO monitoring_thresholds (model_version, metric, status, value, alerts)
               VALUES ('7', 'drift_share', 'ok', 0.1, true)"""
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

        # Only the older crossing is measurable. A newer failed pass or drift row
        # cannot reset its age, even though that newer window is still fresh.
        for status, n, drift_status in (
            ("insufficient_data", 13, None),
            ("unavailable", 600, None),
            ("ok", 600, "unavailable"),
        ):
            with conn.transaction(force_rollback=True):
                for table in ("monitoring_passes", "monitoring_metrics"):
                    conn.execute(
                        f"UPDATE {table} SET window_end = window_end + (now() - %s) - interval '15 minutes'",
                        (end,),
                    )
                conn.execute(
                    """INSERT INTO monitoring_passes (window_end, kind, status, n_entries, model_version)
                       VALUES (now() - interval '10 minutes', 'data', %s, %s, '7')""",
                    (status, n),
                )
                if drift_status:
                    conn.execute(
                        """INSERT INTO monitoring_metrics (window_end, kind, metric, status, value)
                           VALUES (now() - interval '10 minutes', 'drift', 'drift_share', %s, NULL)""",
                        (drift_status,),
                    )
                assert crossed() == 1, (status, n, drift_status)
                for table in ("monitoring_passes", "monitoring_metrics"):
                    conn.execute(
                        f"UPDATE {table} SET window_end = window_end - interval '1 second'"
                    )
                assert crossed() == 0, (status, n, drift_status)

        # Keep both per-version thresholds. The dashboard-only digit row cannot
        # stand in for a disabled drift-share threshold.
        conn.execute(
            """INSERT INTO monitoring_thresholds (model_version, metric, status, value, alerts)
               VALUES ('7', 'digit_mad', 'ok', 0.01, false)"""
        )
        conn.execute("UPDATE monitoring_thresholds SET alerts = false WHERE metric = 'drift_share'")
        assert crossed() == 0
        conn.execute("UPDATE monitoring_thresholds SET alerts = true WHERE metric = 'drift_share'")
        assert crossed() == 1
