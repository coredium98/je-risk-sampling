"""Entry-level features in three tiers: R (raw), T (time), J (provided JET flags).

Tiers R and T use ``TRAINING_COLUMNS`` only, so an entry arriving through the API can be scored.
"""

import json
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

JET_FLAGS = ("weekend", "nwh", "promptly", "top_n", "high_cash")
_QUANTILE_GRID = np.linspace(0.0, 1.0, 101)


def _debits(lines: pd.DataFrame) -> pd.DataFrame:
    return lines[lines["cd_flag"] == "D"]


def entry_cents(lines: pd.DataFrame) -> pd.Series:
    """Sum of debit-line amounts per entry in integer cents (amounts are in cents by contract)."""
    debits = _debits(lines)
    cents = (debits["amount"] * 100).round().astype("int64")
    return cents.groupby(debits["posting_id"]).sum().rename("amount_cents")


def entry_amounts(lines: pd.DataFrame) -> pd.Series:
    """Sum of debit-line amounts per entry, indexed by ``posting_id`` (derived from cents)."""
    return (entry_cents(lines) / 100).rename("amount_total")


def leading_digit(cents: int) -> int:
    return int(str(cents)[0]) if cents >= 1 else 0


def entry_labels(lines: pd.DataFrame) -> pd.Series:
    """Entry label: 1 if any of its lines is labelled anomalous."""
    return lines.groupby("posting_id")["label"].max().rename("label")


def main_accounts(lines: pd.DataFrame) -> pd.Series:
    """Account of the largest debit line of each entry."""
    debits = _debits(lines)
    return debits.loc[debits.groupby("posting_id")["amount"].idxmax()].set_index("posting_id")[
        "gl_account"
    ]


@dataclass
class ReferenceStats:
    """Reference-period statistics frozen at fit time and reused at serve time."""

    account_quantiles: dict[int, list[float]]  # entry amount quantiles per main account
    pooled_quantiles: list[float]  # same, all accounts pooled (unknown-account fallback)
    users: list[str]
    accounts: list[int]  # debit accounts seen in the reference period

    def to_json(self) -> str:
        payload = {
            **self.__dict__,
            "account_quantiles": {str(k): v for k, v in self.account_quantiles.items()},
        }
        return json.dumps(payload, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "ReferenceStats":
        raw = json.loads(text)
        return cls(
            account_quantiles={int(k): v for k, v in raw["account_quantiles"].items()},
            pooled_quantiles=raw["pooled_quantiles"],
            users=raw["users"],
            accounts=raw["accounts"],
        )


def fit_reference(lines: pd.DataFrame) -> ReferenceStats:
    """Fit reference statistics on the reference-period ledger lines."""
    amounts = entry_amounts(lines)
    main = main_accounts(lines).reindex(amounts.index)
    return ReferenceStats(
        account_quantiles={
            int(acc): grp.quantile(_QUANTILE_GRID).tolist() for acc, grp in amounts.groupby(main)
        },
        pooled_quantiles=amounts.quantile(_QUANTILE_GRID).tolist(),
        users=sorted(lines["user"].unique().tolist()),
        accounts=sorted(int(a) for a in _debits(lines)["gl_account"].unique()),
    )


def _percentile(amounts: pd.Series, main: pd.Series, ref: ReferenceStats) -> pd.Series:
    out = pd.Series(0.0, index=amounts.index)
    for acc, idx in amounts.groupby(main).groups.items():
        quantiles = np.asarray(ref.account_quantiles.get(int(acc), ref.pooled_quantiles))
        out.loc[idx] = np.searchsorted(quantiles, amounts.loc[idx].to_numpy(), side="right") / len(
            quantiles
        )
    return out.clip(0.0, 1.0)


def _tier_r(lines: pd.DataFrame, ref: ReferenceStats) -> pd.DataFrame:
    by_entry = lines.groupby("posting_id")
    cents = entry_cents(lines)
    amount = entry_amounts(lines)
    sub_cent = cents.index[cents < 1].tolist()
    if sub_cent:
        raise ValueError(f"entries with a debit total below 1 cent: {sub_cent[:5]}")
    no_debit = sorted(set(lines["posting_id"]) - set(amount.index))
    if no_debit:
        raise ValueError(f"entries without a debit line: {no_debit[:5]}")
    main = main_accounts(lines).reindex(amount.index)
    ids = amount.index
    out = pd.DataFrame(index=ids)
    out["amount_total"] = amount
    out["amount_log"] = np.log1p(amount)
    out["amount_pct_in_account"] = _percentile(amount, main, ref)
    # first digit of the cents total equals the first digit of the currency value (2000.00 -> 2)
    out["first_digit"] = cents.map(leading_digit)
    out["is_round_100"] = (cents % 10_000 == 0).astype(int)
    out["n_lines"] = by_entry.size()
    out["n_debit_lines"] = (lines["cd_flag"] == "D").groupby(lines["posting_id"]).sum()
    out["n_credit_lines"] = out["n_lines"] - out["n_debit_lines"]
    out["n_accounts"] = by_entry["gl_account"].nunique()
    debit_acc = _debits(lines)[["posting_id", "gl_account"]].drop_duplicates()
    for acc in ref.accounts:
        has = debit_acc.loc[debit_acc["gl_account"] == acc, "posting_id"]
        out[f"account_{acc}"] = ids.isin(has).astype(int)
    out["account_unknown"] = (
        (~debit_acc["gl_account"].isin(ref.accounts))
        .groupby(debit_acc["posting_id"])
        .any()
        .reindex(ids, fill_value=False)
        .astype(int)
    )
    out["tax_rate_max"] = by_entry["tax_rate"].max()
    user = by_entry["user"].first()
    for name in ref.users:
        out[f"user_{name}"] = (user == name).astype(int)
    out["user_unknown"] = (~user.isin(ref.users)).astype(int)
    text = by_entry["text"].first()
    out["has_text"] = (text.notna() & (text.fillna("").str.strip() != "")).astype(int)
    return out


def _tier_t(lines: pd.DataFrame) -> pd.DataFrame:
    first = lines.groupby("posting_id").first()
    entered, posted = first["entered_date"], first["posting_date"]
    out = pd.DataFrame(index=first.index)
    out["is_weekend"] = (entered.dt.day_of_week >= 5).astype(int)
    out["posting_hour"] = entered.dt.hour
    # 19:00 is inclusive: hour >= 19 counts as after hours
    out["is_after_hours"] = ((out["posting_hour"] < 7) | (out["posting_hour"] >= 19)).astype(int)
    out["delay_doc_to_post_days"] = (posted - first["document_date"]).dt.days
    out["delay_post_to_entry_days"] = (entered.dt.normalize() - posted).dt.days
    return out


def _tier_j(lines: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in JET_FLAGS if c not in lines.columns]
    if missing:
        raise ValueError(f"tier J needs the JET flag columns, missing: {missing}")
    out = lines.groupby("posting_id")[list(JET_FLAGS)].max()
    return out.add_prefix("jet_")


def indicator_columns(ref: ReferenceStats, tiers: Iterable[str]) -> list[str]:
    """The 0/1 indicator columns of ``build_entry_features(lines, ref, tiers)``, declared here
    next to the code that builds them (``.astype(int)`` of a condition), never inferred from
    observed values. Monitoring stores them with each version's reference so the Evidently
    container accepts a JSON boolean in these columns only. Tier J's flags are copied from the
    ledger as they are (``weekend`` and ``promptly`` take values above 1), so none is declared.
    """
    if isinstance(tiers, str):
        raise TypeError(f"tiers must be a collection of tier names, not the string {tiers!r}")
    tiers = frozenset(tiers)
    columns: list[str] = []
    if "R" in tiers:
        columns += [
            "is_round_100",
            *[f"account_{acc}" for acc in ref.accounts],
            "account_unknown",
            *[f"user_{name}" for name in ref.users],
            "user_unknown",
            "has_text",
        ]
    if "T" in tiers:
        columns += ["is_weekend", "is_after_hours"]
    return columns


def build_entry_features(
    lines: pd.DataFrame, ref: ReferenceStats, tiers: Iterable[str]
) -> pd.DataFrame:
    """Entry-level feature table indexed by ``posting_id`` for the requested tiers.

    ``tiers`` is any collection of tier names ("R", "T", "J"). A plain string is rejected:
    "RT" would otherwise be read character by character.
    """
    if isinstance(tiers, str):
        raise TypeError(f"tiers must be a collection of tier names, not the string {tiers!r}")
    tiers = frozenset(tiers)
    if not tiers:
        raise ValueError("expected at least one tier among 'R', 'T', 'J'")
    unknown = tiers - {"R", "T", "J"}
    if unknown:
        raise ValueError(f"unknown tiers: {sorted(unknown)}")
    parts = []
    if "R" in tiers:
        parts.append(_tier_r(lines, ref))
    if "T" in tiers:
        parts.append(_tier_t(lines))
    if "J" in tiers:
        parts.append(_tier_j(lines))
    return pd.concat(parts, axis=1).sort_index()
