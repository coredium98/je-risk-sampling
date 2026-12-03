from pathlib import Path

import pandas as pd
import pytest

from jerisk.data.download import load_ledger

FIXTURE = Path(__file__).parent / "fixtures" / "ledger_sample.csv"


@pytest.fixture(scope="session")
def sample_ledger() -> pd.DataFrame:
    return load_ledger(FIXTURE)


@pytest.fixture(scope="session")
def ref(sample_ledger: pd.DataFrame):
    from jerisk.data.split import split_by_year
    from jerisk.features.build import fit_reference

    return fit_reference(split_by_year(sample_ledger)[0])


def make_entry(
    amount: float = 100.0,
    entered: str = "2024-03-05 10:00:00",
    user: str = "David",
    gl_account: int = 3400,
    posting_date: str | None = None,
    document_date: str | None = None,
    text: str = "Rake",
) -> pd.DataFrame:
    """Balanced 2-line entry: debit on ``gl_account``, credit on 1600 (Trade payables)."""
    day = entered[:10]
    return pd.DataFrame(
        {
            "posting_id": ["x_1", "x_1"],
            "posting_date": pd.to_datetime([posting_date or day] * 2),
            "document_date": pd.to_datetime([document_date or day] * 2),
            "entered_date": pd.to_datetime([entered] * 2),
            "gl_account": [gl_account, 1600],
            "amount": [float(amount)] * 2,
            "cd_flag": ["D", "C"],
            "tax_rate": [0.0, 0.0],
            "user": [user] * 2,
            "text": [text] * 2,
            "label": [0, 0],
            "marking": [0, 0],
            "promptly": [0, 0],
            "weekend": [0, 0],
            "nwh": [0, 0],
            "top_n": [0, 0],
            "high_cash": [0, 0],
        }
    )
