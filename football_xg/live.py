"""
Nikolozi Gagua - C00303433

Live predictions for the season being played.
StatsBomb has no shot data for current seasons, so the ratings here are built from what Football-Data.co.uk
publishes every week: results and shot counts. Notebook 03 explains and tests every choice made here.
Run `python -m football_xg.live` from the project root to refresh the data and log the coming fixtures.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from football_xg.data import PROJECT_ROOT, RAW_DIR
from football_xg.evaluation import OUTCOMES, match_outcomes, outcome_log_loss
from football_xg.match_model import (
    Ratings, implied_expected_goals, outcome_probabilities, rate_teams, score_matrix, walk_forward,
)
from football_xg.results import (
    LEAGUE_CODES, add_bookmaker_probabilities, average_odds, download, load_football_data, parse_dates,
    read_football_data_csv,
)

FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
FIXTURES_CACHE = RAW_DIR / "football_data" / "fixtures.csv"
LOG_PATH = PROJECT_ROOT / "predictions" / "log.csv"

# the ratings use the season being played and the one before it
CURRENT_SEASON = "2627"
PREVIOUS_SEASON = "2526"

# what one shot is worth in xG. Fitted in notebook 03 on 2015/16, the season where I have my own xG to compare with
XG_PER_SHOT_ON_TARGET = 0.1904
XG_PER_SHOT_OFF_TARGET = 0.0558

# rating settings chosen in notebook 03 on the 2022/23 and 2023/24 seasons
LIVE_XG_WEIGHT = 0.5
LIVE_SHRINKAGE = 0.5
LIVE_HALF_LIFE = 90
LIVE_RHO = -0.028

MATCH_KEY = ["competition", "date", "home_team", "away_team"]
PREDICTION_COLUMNS = ["home_expected", "away_expected", "home", "draw", "away", "over"]
BOOKMAKER_COLUMNS = ["bookmaker_home", "bookmaker_draw", "bookmaker_away", "bookmaker_over"]
# the bookmakers' expected goals aren't logged. They can always be worked out again from the four probabilities
BOOKMAKER_GOALS = ["bookmaker_home_expected", "bookmaker_away_expected"]
LOG_COLUMNS = ["logged_on", *MATCH_KEY, "time", *PREDICTION_COLUMNS, *BOOKMAKER_COLUMNS]


def shot_count_xg(shots: pd.Series, shots_on_target: pd.Series) -> pd.Series:
    """A stand-in for xG made from shot counts: a fixed value for each shot on target and each other shot."""
    return XG_PER_SHOT_ON_TARGET * shots_on_target + XG_PER_SHOT_OFF_TARGET * (shots - shots_on_target)


def prepare_matches(results: pd.DataFrame) -> pd.DataFrame:
    """Get Football-Data.co.uk results ready for the match model.

    Adds the bookmaker probabilities and the shot-count xG, and sorts the matches by date.
    """
    matches = add_bookmaker_probabilities(results)
    matches["kick_off"] = matches["date"]
    for side in ["home", "away"]:
        stand_in = shot_count_xg(matches[f"{side}_shots"], matches[f"{side}_shots_on_target"])
        # a match with no shot counts falls back to the goals that were scored
        matches[f"{side}_xg"] = stand_in.fillna(matches[f"{side}_goals"])
    return matches.sort_values(["date", "competition", "home_team"]).reset_index(drop=True)


def load_seasons(seasons: list[str], refresh_season: str | None = None) -> pd.DataFrame:
    """Every match of the given seasons in the four leagues. `refresh_season` gets downloaded again."""
    frames = [
        load_football_data(competition, season, refresh=season == refresh_season)
        for season in seasons
        for competition in LEAGUE_CODES
    ]
    return prepare_matches(pd.concat(frames, ignore_index=True))


def load_fixtures(refresh: bool = False) -> pd.DataFrame:
    """The fixtures Football-Data.co.uk lists for the coming days in the four leagues, with bookmaker probabilities."""
    raw = read_football_data_csv(download(FIXTURES_URL, FIXTURES_CACHE, refresh))
    league_of = {code: competition for competition, code in LEAGUE_CODES.items()}
    raw = raw[raw["Div"].isin(league_of)]
    if raw.empty:
        # between seasons the file has no fixtures for these leagues
        return pd.DataFrame(columns=[*MATCH_KEY, "time", *BOOKMAKER_COLUMNS])

    fixtures = pd.DataFrame({
        "competition": raw["Div"].map(league_of),
        "date": parse_dates(raw["Date"]),
        "home_team": raw["HomeTeam"],
        "away_team": raw["AwayTeam"],
        "time": raw["Time"],
    })
    fixtures = add_bookmaker_probabilities(fixtures.join(average_odds(raw)))
    return fixtures.sort_values(["date", "time", "competition"]).reset_index(drop=True)


def not_played_yet(fixtures: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """The fixtures that don't have a result in `matches` yet."""
    played = matches[MATCH_KEY].assign(played=True)
    merged = fixtures.merge(played, on=MATCH_KEY, how="left")
    return merged[merged["played"].isna()].drop(columns="played").reset_index(drop=True)


def upcoming_fixtures(matches: pd.DataFrame, today: pd.Timestamp, refresh: bool = False) -> pd.DataFrame:
    """The listed fixtures from `today` on that don't have a result yet."""
    fixtures = not_played_yet(load_fixtures(refresh), matches)
    return fixtures[fixtures["date"] >= today].reset_index(drop=True)


def add_bookmaker_goals(table: pd.DataFrame) -> pd.DataFrame:
    """Add the expected goals that the bookmakers' probabilities imply for each match.

    They don't publish expected goals, so these are worked out from their odds with the same score model as mine.
    """
    probabilities = table[BOOKMAKER_COLUMNS].set_axis([*OUTCOMES, "over"], axis=1)
    return table.assign(**dict(zip(BOOKMAKER_GOALS, implied_expected_goals(probabilities, LIVE_RHO).to_numpy().T)))


def late_fixtures(fixtures: pd.DataFrame, matches: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    """The listed fixtures that have kicked off but that the data knows nothing about yet.

    That means dated `today` or earlier, with no result in `matches`, and later than every result in `matches`,
    so the ratings can't have been built from anything that happened on their day or after it.
    """
    fixtures = not_played_yet(fixtures, matches)
    unseen = (fixtures["date"] <= today) & (fixtures["date"] > matches["date"].max())
    return fixtures[unseen].reset_index(drop=True)


@dataclass
class LiveModel:
    """The ratings of every league as they stand on `as_of`, and the matches they were built from."""

    matches: pd.DataFrame
    ratings: dict[str, Ratings]
    as_of: pd.Timestamp

    @classmethod
    def fit(cls, matches: pd.DataFrame, as_of: pd.Timestamp) -> LiveModel:
        """Rate every league from the matches played before `as_of`, with the settings chosen in notebook 03."""
        matches = matches[matches["kick_off"] < as_of]
        ratings = {}
        for competition, league in matches.groupby("competition"):
            teams = pd.Index(sorted(set(league["home_team"]) | set(league["away_team"])))
            ratings[competition] = rate_teams(league, teams, as_of, LIVE_XG_WEIGHT, LIVE_SHRINKAGE, LIVE_HALF_LIFE)
        return cls(matches, ratings, as_of)

    @classmethod
    def load(cls, refresh: bool = False, as_of: pd.Timestamp | None = None) -> LiveModel:
        """Fit the model on last season and this season. `refresh=True` downloads this season's results again."""
        matches = load_seasons([PREVIOUS_SEASON, CURRENT_SEASON], refresh_season=CURRENT_SEASON if refresh else None)
        return cls.fit(matches, as_of or pd.Timestamp.today().normalize())

    def current_teams(self, competition: str) -> list[str]:
        """The teams playing in the league this season. The ratings also hold last season's relegated teams."""
        this_season = self.matches[
            (self.matches["competition"] == competition) & (self.matches["season"] == self.matches["season"].max())
        ]
        return sorted(set(this_season["home_team"]) | set(this_season["away_team"]))

    def ratings_table(self, competition: str) -> pd.DataFrame:
        """Attack, defence and overall rating for the teams playing in the league this season."""
        return self.ratings[competition].table().loc[lambda table: table.index.isin(self.current_teams(competition))]

    def predict_fixtures(self, fixtures: pd.DataFrame) -> pd.DataFrame:
        """Add both sides' expected goals and the home/draw/away/over 2.5 probabilities to each fixture."""
        predicted = []
        for competition, league in fixtures.groupby("competition"):
            home_expected, away_expected = self.ratings[competition].expected_goals(league["home_team"], league["away_team"])
            probabilities = outcome_probabilities(home_expected, away_expected, LIVE_RHO, index=league.index)
            predicted.append(probabilities.assign(home_expected=home_expected, away_expected=away_expected))
        if not predicted:
            return fixtures.assign(**dict.fromkeys(PREDICTION_COLUMNS, np.nan))
        return fixtures.join(pd.concat(predicted)[PREDICTION_COLUMNS])

    def upcoming(self, refresh: bool = False) -> pd.DataFrame:
        """Predictions for the listed fixtures from `as_of` on. `refresh=True` downloads the fixture list again."""
        return add_bookmaker_goals(self.predict_fixtures(upcoming_fixtures(self.matches, self.as_of, refresh)))

    def predict(self, competition: str, home_team: str, away_team: str) -> dict:
        """One match in full: expected goals, the probabilities and the chance of every score."""
        fixture = pd.DataFrame({"competition": [competition], "home_team": [home_team], "away_team": [away_team]})
        prediction = self.predict_fixtures(fixture).iloc[0]
        scores = score_matrix(prediction["home_expected"], prediction["away_expected"], LIVE_RHO)[0]
        return {**prediction.to_dict(), "scores": scores}


def replay_season(
    matches: pd.DataFrame,
    season: str,
    xg_weight: float = LIVE_XG_WEIGHT,
    shrinkage: float = LIVE_SHRINKAGE,
    half_life: float = LIVE_HALF_LIFE,
) -> pd.DataFrame:
    """Both sides' expected goals for every match of `season`, each predicted from the matches played before it.

    Like the live model, the ratings only see the season itself and the one before it.
    """
    earlier = sorted(other for other in matches["season"].unique() if other < season)
    window = matches[matches["season"].isin([*earlier[-1:], season])]
    start = window.loc[window["season"] == season, "kick_off"].min()
    return walk_forward(window, start, xg_weight, shrinkage, half_life)


def add_scores(predictions: pd.DataFrame) -> pd.DataFrame:
    """Add what happened and how the model and the bookmakers did to predictions that have a result.

    The log loss scores the home/draw/away probabilities. The goals miss is how far the expected goals were from
    the real goals, averaged over the two teams.
    """
    predictions = add_bookmaker_goals(predictions)
    outcomes = match_outcomes(predictions["home_goals"], predictions["away_goals"])
    bookmakers = predictions[BOOKMAKER_COLUMNS[:3]].set_axis(OUTCOMES, axis=1)

    def goals_miss(home_expected: str, away_expected: str) -> pd.Series:
        home_miss = (predictions[home_expected] - predictions["home_goals"]).abs()
        away_miss = (predictions[away_expected] - predictions["away_goals"]).abs()
        return (home_miss + away_miss) / 2

    return predictions.assign(
        outcome=outcomes,
        model_log_loss=outcome_log_loss(outcomes, predictions),
        bookmaker_log_loss=outcome_log_loss(outcomes, bookmakers),
        model_goals_miss=goals_miss("home_expected", "away_expected"),
        bookmaker_goals_miss=goals_miss(*BOOKMAKER_GOALS),
    )


def track_record(matches: pd.DataFrame, season: str | None = None) -> pd.DataFrame:
    """Every played match of a season (the latest one by default) with the live model's prediction and how it scored.

    These predictions are made after the event, but each one only uses the matches before it,
    so it shows what the live model would have said at the time.
    """
    expected = replay_season(matches, season or matches["season"].max())
    probabilities = outcome_probabilities(expected["home_expected"], expected["away_expected"], LIVE_RHO, index=expected.index)
    return add_scores(matches.loc[expected.index].join(expected).join(probabilities))


def read_log(path: Path = LOG_PATH) -> pd.DataFrame:
    """The prediction log, or an empty table if nothing has been logged yet."""
    if not path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    return pd.read_csv(path, parse_dates=["logged_on", "date"])


def logged_in_advance(log: pd.DataFrame) -> pd.Series:
    """True for predictions logged on an earlier day than their match, False for the ones logged late."""
    return log["logged_on"] < log["date"]


def log_predictions(predictions: pd.DataFrame, today: pd.Timestamp, path: Path = LOG_PATH, late: bool = False) -> int:
    """Add predictions to the log and return how many were added.

    Normally only fixtures dated after `today` go in, so nothing is logged once it could have kicked off.
    `late=True` takes the predictions as they are. It's meant for the fixtures from `late_fixtures`, and their
    `logged_on` date shows for good that they were logged late.
    A fixture already in the log is left alone, so the log always keeps the first prediction made for it.
    """
    log = read_log(path)
    new = (predictions if late else predictions[predictions["date"] > today]).assign(logged_on=today)
    already_logged = new.merge(log[MATCH_KEY], on=MATCH_KEY, how="left", indicator=True)["_merge"] == "both"
    new = new[~already_logged.to_numpy()]
    if new.empty:
        return 0

    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [frame for frame in (log, new[LOG_COLUMNS]) if not frame.empty]
    pd.concat(frames, ignore_index=True).to_csv(path, index=False, float_format="%.4f", date_format="%Y-%m-%d")
    return len(new)


def scored_log(matches: pd.DataFrame, path: Path = LOG_PATH) -> pd.DataFrame:
    """The logged predictions whose matches now have a result, with the result and both log losses.

    `in_advance` says whether a prediction was logged before its match day, so the late ones can be scored apart.
    """
    if not path.exists():
        columns = [
            *LOG_COLUMNS, "home_goals", "away_goals", *BOOKMAKER_GOALS, "outcome", "model_log_loss", "bookmaker_log_loss",
            "model_goals_miss", "bookmaker_goals_miss", "in_advance",
        ]
        return pd.DataFrame(columns=columns).astype({"in_advance": bool})

    # DuckDB reads the log straight from the CSV and joins it to the results table in memory
    results = matches[[*MATCH_KEY, "home_goals", "away_goals"]]
    scored = duckdb.sql(f"""
        SELECT log.*, results.home_goals, results.away_goals
        FROM read_csv('{path.as_posix()}') AS log
        JOIN results
          ON  results.competition = log.competition
          AND results.home_team = log.home_team
          AND results.away_team = log.away_team
          AND CAST(results.date AS DATE) = CAST(log.date AS DATE)
        ORDER BY log.date, log.competition
    """).df()
    return add_scores(scored).assign(in_advance=logged_in_advance(scored))


def refresh(today: pd.Timestamp | None = None, late: bool = False) -> pd.DataFrame:
    """Download the latest results and fixtures, predict the fixtures and log the ones still to come.

    `late=True` also logs the fixtures that have kicked off but whose results the data doesn't have yet.
    That's for catching up after days when this wasn't run. The daily job never needs it.
    """
    today = today or pd.Timestamp.today().normalize()
    matches = load_seasons([PREVIOUS_SEASON, CURRENT_SEASON], refresh_season=CURRENT_SEASON)
    model = LiveModel.fit(matches, today)
    predictions = model.upcoming(refresh=True)
    added = log_predictions(predictions, today)

    print(f"Results up to {matches['date'].max():%d %B %Y}, {len(predictions)} fixtures predicted, {added} added to the log")
    if late:
        # checked against every result downloaded, not only the ones from before today that the ratings use
        started = model.predict_fixtures(late_fixtures(load_fixtures(), matches, today))
        added_late = log_predictions(started, today, late=True)
        print(f"{len(started)} fixtures have kicked off without a result in the data, {added_late} added to the log as late")

    scored = scored_log(model.matches)
    for label, group in [("in advance", scored[scored["in_advance"]]), ("late", scored[~scored["in_advance"]])]:
        if not group.empty:
            print(f"Logged {label} and played: {len(group)}, log loss {group['model_log_loss'].mean():.3f} "
                  f"(bookmakers {group['bookmaker_log_loss'].mean():.3f}), goals miss {group['model_goals_miss'].mean():.3f} "
                  f"(bookmakers {group['bookmaker_goals_miss'].mean():.3f})")
    return predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Refresh the data and log the coming fixtures.")
    parser.add_argument("--late", action="store_true",
                        help="also log fixtures that have kicked off but whose results aren't in the data yet")
    refresh(late=parser.parse_args().late)
