"""
Nikolozi Gagua - C00303433

Scoring helpers for comparing xG models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def score_predictions(y_true: np.ndarray, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    """Log loss, Brier score and ROC AUC for each model, plus total xG against the real goal count."""
    rows = []
    for name, probabilities in predictions.items():
        rows.append({
            "model": name,
            "log_loss": log_loss(y_true, probabilities),
            "brier_score": brier_score_loss(y_true, probabilities),
            "roc_auc": roc_auc_score(y_true, probabilities),
            "total_xg": float(np.sum(probabilities)),
        })

    table = pd.DataFrame(rows).set_index("model")
    table["actual_goals"] = int(np.sum(y_true))
    # how much of the baseline's log loss each model removes (first model = baseline)
    baseline = table["log_loss"].iloc[0]
    table["improvement_vs_baseline"] = 1 - table["log_loss"] / baseline
    return table


def _per_shot_log_loss(y_true: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    p = np.clip(probabilities, 1e-15, 1 - 1e-15)
    return -(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))


def bootstrap_log_loss_gap(
    y_true: np.ndarray,
    probabilities_a: np.ndarray,
    probabilities_b: np.ndarray,
    match_ids: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> np.ndarray:
    """Log loss of model A minus model B over bootstrap resamples. Negative means A is better.

    Whole matches get resampled rather than single shots, since shots from the same game aren't independent.
    """
    y_true = np.asarray(y_true)
    loss_a = _per_shot_log_loss(y_true, np.asarray(probabilities_a))
    loss_b = _per_shot_log_loss(y_true, np.asarray(probabilities_b))
    gap = loss_a - loss_b
    per_match = pd.DataFrame({"match_id": match_ids, "gap": gap}).groupby("match_id")["gap"].agg(["sum", "size"])

    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(per_match), size=(n_resamples, len(per_match)))
    gap_sums = per_match["sum"].to_numpy()[picks].sum(axis=1)
    shot_counts = per_match["size"].to_numpy()[picks].sum(axis=1)
    return gap_sums / shot_counts
