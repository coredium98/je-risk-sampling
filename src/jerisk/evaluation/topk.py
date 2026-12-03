"""Evaluation of fixed-budget journal entry rankings."""

import numpy as np
import pandas as pd


def production_k(n: int) -> int:
    """One percent, rounded half to even, with a minimum of one entry."""
    return max(1, round(0.01 * n))


def _validate_labels(labels: pd.Series) -> None:
    if labels.empty or not labels.index.is_unique or not labels.isin([0, 1]).all():
        raise ValueError("expected one binary label per entry")


def _expected_hits(scores, labels, k):
    _validate_labels(labels)
    if not scores.index.is_unique or not scores.index.sort_values().equals(
        labels.index.sort_values()
    ):
        raise ValueError("scores and labels must cover the same unique entries")
    if k < 1 or not np.isfinite(scores).all():
        raise ValueError("expected a positive budget and finite scores")
    budget = min(k, len(scores))
    boundary = scores.nlargest(budget).iloc[-1]
    above = scores > boundary
    tied = scores == boundary
    slots = budget - above.sum()
    hits = labels.loc[above].sum() + slots * labels.loc[tied].mean()
    return hits, budget


def topk_hit_rate(scores, labels, k) -> float:
    """Expected precision with uniform boundary ties and K capped at population size."""
    hits, budget = _expected_hits(scores, labels, k)
    return float(hits / budget)


def topk_recall(scores, labels, k) -> float:
    """Expected recall; undefined when the population has no positives."""
    hits, _ = _expected_hits(scores, labels, k)
    positives = labels.sum()
    if not positives:
        raise ValueError("recall requires at least one positive label")
    return float(hits / positives)


def random_baseline_hit_rate(labels) -> float:
    _validate_labels(labels)
    return float(labels.mean())
