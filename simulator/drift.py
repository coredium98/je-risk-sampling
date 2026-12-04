"""Generate synthetic audit traffic from whole journal entries."""

import numpy as np
import pandas as pd

from jerisk.data.schema import TRAINING_COLUMNS


def inject_manipulation(entries, share, rng):
    """Add synthetic entries until their share of the resulting population is near share.

    The four equally frequent scenarios use local synthetic markings 1 through 4.
    Original DIB markings are preserved; is_injected distinguishes the two populations.
    """
    if not 0 <= share < 1:
        raise ValueError("share must be in [0, 1)")
    original = entries.loc[:, [*TRAINING_COLUMNS, "label", "marking"]].assign(is_injected=0)
    ids = original.posting_id.unique()
    count = round(len(ids) * share / (1 - share))
    if not count:
        return original
    # Allocate IDs before the live toggle is applied, so restarting the same stream
    # with drift enabled at a different time cannot assign an old ID to a new payload.
    existing = set(ids)
    new_ids = []
    serial = 0
    while len(new_ids) < count:
        serial += 1
        candidate = f"inj-{serial}"
        if candidate not in existing:
            new_ids.append(candidate)
    scenarios = np.arange(count) % 4 + 1
    rng.shuffle(scenarios)
    schedule = pd.DataFrame(
        {"posting_id": rng.choice(ids, count), "new_id": new_ids, "scenario": scenarios}
    )
    copies = schedule.merge(original, on="posting_id", sort=False)
    copies["posting_id"] = copies.pop("new_id")
    copies["marking"] = copies.pop("scenario")
    copies["label"] = 1
    copies["is_injected"] = 1

    # Amount scenarios use one source account from each side and book identical
    # integer cents to both. Concentrating debit totals on 9 shifts the entry profile.
    amounts = copies[copies.marking.isin([1, 2])].drop_duplicates(["posting_id", "cd_flag"]).copy()
    amounts_by_id = {}
    for posting_id, marking in (
        amounts[["posting_id", "marking"]].drop_duplicates().itertuples(index=False)
    ):
        cents = int(rng.integers(900001, 999999)) if marking == 1 else 900000
        amounts_by_id[posting_id] = cents / 100
    amounts["amount"] = amounts.posting_id.map(amounts_by_id)
    other = copies[copies.marking.isin([3, 4])].copy()
    late = other.marking.eq(4)
    user = "synthetic-after-hours"
    users = set(original.user)
    while user in users:
        user += "-new"
    other.loc[late, "user"] = user
    other.loc[late, "entered_date"] = other.loc[late, "entered_date"].dt.normalize() + pd.Timedelta(
        hours=23
    )
    return pd.concat([original, amounts, other], ignore_index=True)
