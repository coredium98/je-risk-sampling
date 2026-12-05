"""Exercise the panel SQL after expanding Grafana's time filter on both databases."""

from pathlib import Path

import pytest
import sqlalchemy as sa
from test_api_integration import DATABASE_URL


@pytest.mark.parametrize(
    "url", ["sqlite://", pytest.param(DATABASE_URL, marks=pytest.mark.integration)]
)
def test_feedback_window(url):
    sql = (Path(__file__).parents[1] / "db/disagreement_rate_window.sql").read_text()
    query = sa.text(sql.replace("$__timeFilter(created_at)", "created_at BETWEEN :start AND :end"))
    engine = sa.create_engine(url)
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql(
                "CREATE TEMPORARY TABLE overrules (id integer, posting_id text, decision text, created_at timestamp)"
            )
            conn.exec_driver_sql("""INSERT INTO overrules VALUES
                (1,'A','accept','2024-01-01'), (2,'A','overrule','2024-02-01'),
                (3,'B','overrule','2024-02-02'), (4,'B','accept','2024-02-03'),
                (5,'A','accept','2024-03-01'), (6,'C','accept','2024-03-02')""")
            assert conn.scalar(query, {"start": "2024-02-01", "end": "2024-02-29"}) == 0.5
            assert conn.scalar(query, {"start": "2024-04-01", "end": "2024-04-30"}) is None
    finally:
        engine.dispose()
