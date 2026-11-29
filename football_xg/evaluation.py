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


# --- match predictions (Part 2) ---

OUTCOMES = ["home", "draw", "away"]


def match_outcomes(home_goals, away_goals) -> np.ndarray:
    """'home', 'draw' or 'away' for each match."""
    home_goals, away_goals = np.asarray(home_goals), np.asarray(away_goals)
    return np.select([home_goals > away_goals, home_goals == away_goals], ["home", "draw"], default="away")


def outcome_log_loss(outcomes, probabilities: pd.DataFrame) -> np.ndarray:
    """Log loss of each match: minus the log of the probability given to what actually happened."""
    happened = np.asarray(outcomes)[:, None] == np.array(OUTCOMES)
    return -np.log(probabilities[OUTCOMES].to_numpy()[happened])


def outcome_brier_score(outcomes, probabilities: pd.DataFrame) -> np.ndarray:
    """Brier score of each match: the squared gaps between the three probabilities and what happened, added up."""
    happened = np.asarray(outcomes)[:, None] == np.array(OUTCOMES)
    return ((probabilities[OUTCOMES].to_numpy() - happened) ** 2).sum(axis=1)


def score_match_predictions(outcomes, predictions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Log loss, Brier score and how often the favourite won, for each set of home/draw/away probabilities."""
    rows = []
    for name, probabilities in predictions.items():
        favourite = np.array(OUTCOMES)[probabilities[OUTCOMES].to_numpy().argmax(axis=1)]
        rows.append({
            "model": name,
            "log_loss": outcome_log_loss(outcomes, probabilities).mean(),
            "brier_score": outcome_brier_score(outcomes, probabilities).mean(),
            "favourite_won": (favourite == np.asarray(outcomes)).mean(),
        })
    return pd.DataFrame(rows).set_index("model")


def bootstrap_mean_gap(loss_a, loss_b, n_resamples: int = 2000, seed: int = 42) -> np.ndarray:
    """Mean loss of model A minus model B over bootstrap resamples of the matches. Negative means A is better."""
    gap = np.asarray(loss_a) - np.asarray(loss_b)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(gap), size=(n_resamples, len(gap)))
    return gap[picks].mean(axis=1)
