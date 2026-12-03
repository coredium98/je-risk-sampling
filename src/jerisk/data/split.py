"""Entry-level splits: by year, then a frozen stratified holdout."""

import hashlib

import numpy as np
import pandas as pd


def split_by_year(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into (2023, 2024) by the year of each entry's first line posting date.

    An entry (all lines sharing a ``posting_id``) is never split across the two frames.
    Raises ``ValueError`` if any entry's first-line year is neither 2023 nor 2024.
    """
    first_year = df.groupby("posting_id", sort=False)["posting_date"].transform("first").dt.year
    unsupported = ~first_year.isin([2023, 2024])
    if unsupported.any():
        ids = list(dict.fromkeys(df.loc[unsupported, "posting_id"]))[:5]
        raise ValueError(f"entries outside 2023-2024 (first 5 posting_ids): {ids}")
    return df[first_year == 2023], df[first_year == 2024]


def entry_ids_hash(posting_ids) -> str:
    """SHA-256 hex digest of the sorted unique ``posting_id`` values joined by newlines."""
    return hashlib.sha256("\n".join(sorted(set(posting_ids))).encode("utf-8")).hexdigest()


def holdout_split(
    df_2023: pd.DataFrame, frac: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Entry-level holdout split stratified by entry label.

    Returns ``(train, holdout, holdout_hash)`` where the hash is ``entry_ids_hash`` of the
    holdout ``posting_id`` values. Deterministic for a given input.
    """
    labels = df_2023.groupby("posting_id")["label"].max().sort_index()
    rng = np.random.default_rng(seed)
    holdout_ids: list[str] = []
    for _, ids in labels.groupby(labels):
        ids_sorted = np.array(sorted(ids.index))
        n_holdout = round(len(ids_sorted) * frac)
        holdout_ids.extend(rng.choice(ids_sorted, size=n_holdout, replace=False).tolist())
    in_holdout = df_2023["posting_id"].isin(holdout_ids)
    return df_2023[~in_holdout], df_2023[in_holdout], entry_ids_hash(holdout_ids)
