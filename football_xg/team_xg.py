"""
Nikolozi Gagua - C00303433

Gives every shot of the season an xG value and adds the shots up into one row per match.
Run `python -m football_xg.team_xg` from the project root to build both tables.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, cross_val_predict

from football_xg.data import MATCHES_PATH, PROCESSED_DIR, load_datasets
from football_xg.features import build_features
from football_xg.models import SPLIT_DATE, tuned_lightgbm_xg
from football_xg.results import RESULTS_PATH, load_results

SHOT_XG_PATH = PROCESSED_DIR / "shot_xg.parquet"
MATCH_TABLE_PATH = PROCESSED_DIR / "match_table.parquet"

# one row per match: the score, each side's total xG and shot count, and the bookmaker's probabilities
MATCH_TABLE_SQL = """
    WITH team_xg AS (
        SELECT match_id, team, SUM(xg) AS xg, COUNT(*) AS shots
        FROM read_parquet('{shot_xg}')
        GROUP BY match_id, team
    )
    SELECT
        m.match_id, m.competition, m.kick_off, m.home_team, m.away_team,
        m.home_score AS home_goals, m.away_score AS away_goals,
        COALESCE(home.xg, 0) AS home_xg, COALESCE(away.xg, 0) AS away_xg,
        COALESCE(home.shots, 0) AS home_shots, COALESCE(away.shots, 0) AS away_shots,
        r.bookmaker_home, r.bookmaker_draw, r.bookmaker_away, r.bookmaker_over
    FROM read_parquet('{matches}') AS m
    JOIN read_parquet('{results}') AS r ON r.match_id = m.match_id
    LEFT JOIN team_xg AS home ON home.match_id = m.match_id AND home.team = m.home_team
    LEFT JOIN team_xg AS away ON away.match_id = m.match_id AND away.team = m.away_team
    ORDER BY m.kick_off, m.match_id
"""


def season_shot_xg(shots: pd.DataFrame, n_folds: int = 5) -> pd.Series:
    """xG for every shot of the season, always from a model that never saw that shot's match.

    Shots after the split date are scored by the Part 1 model, which is trained on everything before it.
    The model can't score its own training shots fairly, so the shots before the split are cut into
    `n_folds` groups of whole matches and each group is scored by a model trained on the other groups.
    """
    is_penalty = shots["shot_type"] == "Penalty"
    before_split = shots["kick_off"] < SPLIT_DATE

    open_shots = shots[~is_penalty]
    features = build_features(open_shots)
    target = open_shots["is_goal"]
    is_train = before_split[~is_penalty].to_numpy()
    X_train, y_train = features[is_train], target[is_train]

    model = tuned_lightgbm_xg()
    xg = pd.Series(np.nan, index=shots.index, name="xg")

    out_of_fold = cross_val_predict(
        clone(model),
        X_train,
        y_train,
        groups=open_shots.loc[is_train, "match_id"],
        cv=GroupKFold(n_splits=n_folds),
        method="predict_proba",
    )
    xg.loc[X_train.index] = out_of_fold[:, 1]

    model.fit(X_train, y_train)
    xg.loc[features.index[~is_train]] = model.predict_proba(features[~is_train])[:, 1]

    # penalties all get the conversion rate from before the split, same as in Part 1
    xg[is_penalty] = shots.loc[is_penalty & before_split, "is_goal"].mean()
    return xg


def build_shot_xg() -> pd.DataFrame:
    """Score every shot and save the result as parquet."""
    shots, _ = load_datasets()
    shot_xg = shots[["match_id", "shot_id", "kick_off", "team", "player", "shot_type", "is_goal", "statsbomb_xg"]].copy()
    shot_xg["xg"] = season_shot_xg(shots)
    shot_xg.to_parquet(SHOT_XG_PATH, index=False)
    return shot_xg


def build_match_table() -> pd.DataFrame:
    """Join shots, matches and odds into one row per match with DuckDB, and save it as parquet."""
    load_results()
    if not SHOT_XG_PATH.exists():
        build_shot_xg()

    query = MATCH_TABLE_SQL.format(
        shot_xg=SHOT_XG_PATH.as_posix(),
        matches=MATCHES_PATH.as_posix(),
        results=RESULTS_PATH.as_posix(),
    )
    match_table = duckdb.sql(query).df()
    match_table.to_parquet(MATCH_TABLE_PATH, index=False)
    return match_table


def load_match_table(rebuild: bool = False) -> pd.DataFrame:
    """Read the saved match table, building it first if it isn't there yet."""
    if rebuild or not MATCH_TABLE_PATH.exists():
        return build_match_table()
    return pd.read_parquet(MATCH_TABLE_PATH)


if __name__ == "__main__":
    shot_xg = build_shot_xg()
    match_table = build_match_table()
    print(f"Saved xG for {len(shot_xg):,} shots and a table of {len(match_table):,} matches to {PROCESSED_DIR}")
