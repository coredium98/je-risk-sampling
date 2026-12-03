"""Evaluation of fixed-budget journal entry rankings."""

import numpy as np
import pandas as pd


def production_k(n: int) -> int:
    return max(1, round(0.01 * n))


def _validate_labels(labels: pd.Series) -> None:
    if labels.empty or not labels.index.is_unique or not labels.isin([0, 1]).all():
        raise ValueError("expected one binary label per entry")


def _selected_labels(scores, labels, k):
    _validate_labels(labels)
    if not scores.index.is_unique or not scores.index.sort_values().equals(
        labels.index.sort_values()
    ):
        raise ValueError("scores and labels must cover the same unique entries")
    if k < 1 or not np.isfinite(scores).all():
        raise ValueError("expected a positive budget and finite scores")
    # Sorting by ID first gives tied scores a reproducible order.
    selected = scores.sort_index().nlargest(k).index
    return labels.loc[selected]


def topk_hit_rate(scores, labels, k) -> float:
    return float(_selected_labels(scores, labels, k).mean())


def topk_recall(scores, labels, k) -> float:
    hits = _selected_labels(scores, labels, k).sum()
    positives = labels.sum()
    return float(hits / positives) if positives else 0.0


def random_baseline_hit_rate(labels) -> float:
    _validate_labels(labels)
    return float(labels.mean())
