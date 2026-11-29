"""
Nikolozi Gagua - C00303433

The prediction API: the live model's ratings and predictions as JSON.
Run `python -m uvicorn football_xg.api:app` from the project root and open http://127.0.0.1:8000/docs to try it.
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel

from football_xg import live

League = Literal["Premier League", "La Liga", "Serie A", "Ligue 1"]

app = FastAPI(
    title="Football Goals Predictor",
    description="Expected goals and match probabilities for the Premier League, La Liga, Serie A and Ligue 1.",
)


class Probabilities(BaseModel):
    home_win: float
    draw: float
    away_win: float
    over_2_5_goals: float


class Score(BaseModel):
    score: str
    probability: float


class Prediction(BaseModel):
    league: str
    home_team: str
    away_team: str
    home_expected_goals: float
    away_expected_goals: float
    model: Probabilities
    likely_scores: list[Score]


class Fixture(BaseModel):
    league: str
    date: date
    time: str
    home_team: str
    away_team: str
    home_expected_goals: float
    away_expected_goals: float
    model: Probabilities
    bookmakers: Probabilities
    # not published by the bookmakers: worked out from their odds
    bookmakers_home_expected_goals: float | None
    bookmakers_away_expected_goals: float | None


class Rating(BaseModel):
    team: str
    attack: float
    defence: float
    overall: float


class LeagueRatings(BaseModel):
    league: str
    average_goals: float
    home_advantage: float
    teams: list[Rating]


class ScoreCard(BaseModel):
    matches: int
    model_log_loss: float | None
    bookmaker_log_loss: float | None
    model_goals_miss: float | None
    bookmaker_goals_miss: float | None


class TrackRecord(BaseModel):
    logged_in_advance: ScoreCard
    logged_late: ScoreCard
    season_replay: ScoreCard


@lru_cache(maxsize=1)
def load_day(day: date) -> tuple[live.LiveModel, pd.DataFrame]:
    """Download the latest data, fit the model and predict the coming fixtures.

    Cached on the date, so all of this happens on the first request of the day and not on every request.
    """
    model = live.LiveModel.load(refresh=True, as_of=pd.Timestamp(day))
    return model, model.upcoming(refresh=True)


@lru_cache(maxsize=1)
def replay_day(day: date) -> pd.DataFrame:
    """Every match of the season so far, predicted from the matches before it. Takes a few seconds, so it's cached too."""
    model, _ = load_day(day)
    return live.track_record(model.matches)


# the endpoints get their data through these three functions, so the tests can swap in a small made-up league
def get_model() -> live.LiveModel:
    return load_day(date.today())[0]


def get_fixtures() -> pd.DataFrame:
    return load_day(date.today())[1]


def get_replay() -> pd.DataFrame:
    return replay_day(date.today())


def check_team(model: live.LiveModel, league: str, team: str) -> None:
    if team not in model.current_teams(league):
        raise HTTPException(404, f"'{team}' isn't a {league} team this season. See /teams for the names.")


def probabilities(row, prefix: str = "") -> Probabilities:
    return Probabilities(
        home_win=round(row[f"{prefix}home"], 4),
        draw=round(row[f"{prefix}draw"], 4),
        away_win=round(row[f"{prefix}away"], 4),
        over_2_5_goals=round(row[f"{prefix}over"], 4),
    )


def rounded_or_none(value: float, digits: int = 3) -> float | None:
    return None if pd.isna(value) else round(float(value), digits)


def score_card(scored: pd.DataFrame) -> ScoreCard:
    measures = ["model_log_loss", "bookmaker_log_loss", "model_goals_miss", "bookmaker_goals_miss"]
    if scored.empty:
        return ScoreCard(matches=0, **dict.fromkeys(measures))
    averages = scored[measures].mean()
    return ScoreCard(matches=len(scored), **{measure: rounded_or_none(averages[measure], 4) for measure in measures})


@app.get("/")
def about(model: live.LiveModel = Depends(get_model)) -> dict:
    """What the API is and how fresh its data is."""
    return {
        "name": app.title,
        "leagues": list(model.ratings),
        "results_up_to": model.matches["date"].max().date(),
        "matches_used": len(model.matches),
        "docs": "/docs",
    }


@app.get("/teams")
def teams(model: live.LiveModel = Depends(get_model)) -> dict[str, list[str]]:
    """The teams in each league this season, spelled the way the other endpoints expect."""
    return {league: model.current_teams(league) for league in model.ratings}


@app.get("/ratings/{league}")
def ratings(league: League, model: live.LiveModel = Depends(get_model)) -> LeagueRatings:
    """Attack and defence rating of every team in a league, best first. 0 is the league average."""
    fitted = model.ratings[league]
    table = model.ratings_table(league).round(3)
    return LeagueRatings(
        league=league,
        # what an average team scores away from home, and how many times more it scores at home
        average_goals=round(float(np.exp(fitted.base)), 3),
        home_advantage=round(float(np.exp(fitted.home_advantage)), 3),
        teams=[Rating(team=team, **row) for team, row in table.iterrows()],
    )


@app.get("/predict")
def predict(league: League, home_team: str, away_team: str, model: live.LiveModel = Depends(get_model)) -> Prediction:
    """Expected goals, result probabilities and the five most likely scores for any two teams in a league."""
    check_team(model, league, home_team)
    check_team(model, league, away_team)
    if home_team == away_team:
        raise HTTPException(400, "A team can't play itself.")

    prediction = model.predict(league, home_team, away_team)
    scores = prediction["scores"]
    most_likely = np.argsort(scores, axis=None)[::-1][:5]
    home_goals, away_goals = np.unravel_index(most_likely, scores.shape)
    return Prediction(
        league=league,
        home_team=home_team,
        away_team=away_team,
        home_expected_goals=round(prediction["home_expected"], 3),
        away_expected_goals=round(prediction["away_expected"], 3),
        model=probabilities(prediction),
        likely_scores=[
            Score(score=f"{home}-{away}", probability=round(float(scores[home, away]), 4))
            for home, away in zip(home_goals, away_goals)
        ],
    )


@app.get("/fixtures")
def fixtures(league: League | None = None, predictions: pd.DataFrame = Depends(get_fixtures)) -> list[Fixture]:
    """The coming fixtures with the model's probabilities and expected goals next to the bookmakers'.

    The bookmakers' expected goals are the ones their odds imply. They don't publish any.
    """
    if league is not None:
        predictions = predictions[predictions["competition"] == league]
    return [
        Fixture(
            league=row["competition"],
            date=row["date"].date(),
            time=row["time"],
            home_team=row["home_team"],
            away_team=row["away_team"],
            home_expected_goals=round(row["home_expected"], 3),
            away_expected_goals=round(row["away_expected"], 3),
            model=probabilities(row),
            bookmakers=probabilities(row, prefix="bookmaker_"),
            bookmakers_home_expected_goals=rounded_or_none(row["bookmaker_home_expected"]),
            bookmakers_away_expected_goals=rounded_or_none(row["bookmaker_away_expected"]),
        )
        for _, row in predictions.iterrows()
    ]


@app.get("/track-record")
def track_record(
    model: live.LiveModel = Depends(get_model), replay: pd.DataFrame = Depends(get_replay)
) -> TrackRecord:
    """How the predictions have done against the bookmakers. Lower is better for both measures.

    The log loss scores the result probabilities, and the goals miss is how far the expected goals were from the
    real goals per team.

    `logged_in_advance` are the predictions saved before the day of the match by the daily refresh.
    `logged_late` were saved after kick-off but before the result was in the data, so they count for less.
    `season_replay` goes back over every match of the season so far and predicts it from the matches before it.
    """
    scored = live.scored_log(model.matches, live.LOG_PATH)
    return TrackRecord(
        logged_in_advance=score_card(scored[scored["in_advance"]]),
        logged_late=score_card(scored[~scored["in_advance"]]),
        season_replay=score_card(replay),
    )
