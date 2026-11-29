"""
Nikolozi Gagua - C00303433

A small made-up league for the tests, so they run in a few seconds and never touch the network.
"""
import itertools

import numpy as np
import pandas as pd
import pytest

from football_xg import live

# how strong each made-up team is. Alpha should come out on top of the ratings and Echo at the bottom
STRENGTH = {"Alpha": 0.8, "Bravo": 0.4, "Charlie": 0.0, "Delta": -0.4, "Echo": -0.8}
SEASON_STARTS = {"2526": "2025-08-16", "2627": "2026-08-15"}


def make_season(season: str, rng: np.random.Generator) -> pd.DataFrame:
    """Every team plays every other team home and away three times, two matches a week."""
    fixtures = list(itertools.permutations(STRENGTH, 2)) * 3
    gap = np.array([STRENGTH[home] - STRENGTH[away] for home, away in fixtures])
    home_goals = rng.poisson(np.exp(0.1 + 0.25 + gap / 2))
    away_goals = rng.poisson(np.exp(0.1 - gap / 2))
    home_on_target = home_goals + rng.poisson(3, len(fixtures))
    away_on_target = away_goals + rng.poisson(3, len(fixtures))
    return pd.DataFrame({
        "competition": "Premier League",
        "season": season,
        "date": pd.Timestamp(SEASON_STARTS[season]) + pd.to_timedelta(7 * (np.arange(len(fixtures)) // 2), unit="D"),
        "home_team": [home for home, _ in fixtures],
        "away_team": [away for _, away in fixtures],
        "home_goals": home_goals,
        "away_goals": away_goals,
        "home_shots": home_on_target + rng.poisson(6, len(fixtures)),
        "away_shots": away_on_target + rng.poisson(6, len(fixtures)),
        "home_shots_on_target": home_on_target,
        "away_shots_on_target": away_on_target,
        "odds_home": 2.4,
        "odds_draw": 3.4,
        "odds_away": 3.1,
        "odds_over": 1.9,
        "odds_under": 1.95,
    })


@pytest.fixture(scope="session")
def matches() -> pd.DataFrame:
    """Two seasons of the made-up league, in the same shape as `live.load_seasons` returns."""
    rng = np.random.default_rng(42)
    return live.prepare_matches(pd.concat([make_season(season, rng) for season in SEASON_STARTS], ignore_index=True))


@pytest.fixture(scope="session")
def model(matches) -> live.LiveModel:
    return live.LiveModel.fit(matches, matches["date"].max() + pd.Timedelta(days=1))


@pytest.fixture(scope="session")
def fixtures(model) -> pd.DataFrame:
    """Three fixtures: one the day before the model's date, one on it and one the day after."""
    return pd.DataFrame({
        "competition": "Premier League",
        "date": [model.as_of - pd.Timedelta(days=1), model.as_of, model.as_of + pd.Timedelta(days=1)],
        "home_team": ["Alpha", "Bravo", "Echo"],
        "away_team": ["Echo", "Charlie", "Alpha"],
        "time": ["15:00", "17:30", "20:00"],
        "bookmaker_home": [0.70, 0.45, 0.10],
        "bookmaker_draw": [0.20, 0.30, 0.20],
        "bookmaker_away": [0.10, 0.25, 0.70],
        "bookmaker_over": [0.60, 0.50, 0.60],
    })
