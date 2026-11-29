"""
Nikolozi Gagua - C00303433

Downloads results, shot counts and bookmaker odds from Football-Data.co.uk.
The 2015/16 season gets lined up with the StatsBomb matches (Part 2). Later seasons are used for the live
predictions (Part 3).
Run `python -m football_xg.results` from the project root to build the 2015/16 table.
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests

from football_xg.data import MATCHES_PATH, PROCESSED_DIR, RAW_DIR

FOOTBALL_DATA_URL = "https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
RESULTS_PATH = PROCESSED_DIR / "results.parquet"

# Football-Data.co.uk writes seasons as four digits, so 2015/16 is "1516"
STATSBOMB_SEASON = "1516"

# Football-Data.co.uk's file code for each league
LEAGUE_CODES = {"Premier League": "E0", "La Liga": "SP1", "Serie A": "I1", "Ligue 1": "F1"}

# Football-Data.co.uk name -> StatsBomb name, for the 2015/16 teams the two sources spell differently
TEAM_NAMES = {
    # Premier League
    "Bournemouth": "AFC Bournemouth",
    "Leicester": "Leicester City",
    "Man City": "Manchester City",
    "Man United": "Manchester United",
    "Newcastle": "Newcastle United",
    "Norwich": "Norwich City",
    "Stoke": "Stoke City",
    "Swansea": "Swansea City",
    "Tottenham": "Tottenham Hotspur",
    "West Brom": "West Bromwich Albion",
    "West Ham": "West Ham United",
    # La Liga
    "Ath Bilbao": "Athletic Club",
    "Ath Madrid": "Atlético Madrid",
    "Betis": "Real Betis",
    "Celta": "Celta Vigo",
    "Espanol": "Espanyol",
    "La Coruna": "RC Deportivo La Coruña",
    "Levante": "Levante UD",
    "Malaga": "Málaga",
    "Sociedad": "Real Sociedad",
    "Sp Gijon": "Sporting Gijón",
    "Vallecano": "Rayo Vallecano",
    # Serie A
    "Inter": "Inter Milan",
    "Milan": "AC Milan",
    "Roma": "AS Roma",
    "Verona": "Hellas Verona",
    # Ligue 1
    "Ajaccio GFCO": "Gazélec Ajaccio",
    "Caen": "Stade Malherbe Caen",
    "Marseille": "Olympique de Marseille",
    "Monaco": "AS Monaco",
    "Nice": "OGC Nice",
    "Paris SG": "Paris Saint-Germain",
    "Reims": "Stade de Reims",
    "St Etienne": "Saint-Étienne",
}

# the average odds across all the bookmakers Football-Data.co.uk collects.
# Up to 2018/19 the columns are called "BbAv...", from 2019/20 on just "Avg..."
ODDS_COLUMNS = {
    "odds_home": ["BbAvH", "AvgH"],
    "odds_draw": ["BbAvD", "AvgD"],
    "odds_away": ["BbAvA", "AvgA"],
    "odds_over": ["BbAv>2.5", "Avg>2.5"],
    "odds_under": ["BbAv<2.5", "Avg<2.5"],
}


def download(url: str, cache: Path, refresh: bool = False) -> bytes:
    """A file from Football-Data.co.uk. It is downloaded once and then read from the cache.

    `refresh=True` downloads it again. If that fails (no connection) the cached copy is used instead,
    so the predictions still work offline.
    """
    if refresh or not cache.exists():
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
        except requests.RequestException:
            if not cache.exists():
                raise
        else:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(response.content)
    return cache.read_bytes()


def read_football_data_csv(content: bytes) -> pd.DataFrame:
    """Read one of Football-Data.co.uk's CSV files.

    Some of the files start with a byte-order mark, which would end up in the first column's name,
    and a couple end with an empty row.
    """
    text = content.removeprefix(b"\xef\xbb\xbf").decode("latin-1")
    return pd.read_csv(io.StringIO(text)).dropna(subset=["HomeTeam"])


def parse_dates(dates: pd.Series) -> pd.Series:
    """Football-Data.co.uk dates. Most files write the year in full (08/08/2015), a few older ones don't (21/08/15)."""
    date_format = "%d/%m/%Y" if len(dates.iloc[0]) == 10 else "%d/%m/%y"
    return pd.to_datetime(dates, format=date_format)


def average_odds(raw: pd.DataFrame) -> pd.DataFrame:
    """The average home/draw/away and over/under 2.5 odds, whichever way the file names the columns."""
    odds = {}
    for name, candidates in ODDS_COLUMNS.items():
        column = next(candidate for candidate in candidates if candidate in raw.columns)
        odds[name] = raw[column]
    return pd.DataFrame(odds)


def load_football_data(competition: str, season: str = STATSBOMB_SEASON, refresh: bool = False) -> pd.DataFrame:
    """One league season: results, shot counts and average odds, with Football-Data.co.uk's team names.

    `refresh=True` downloads the file again, which the season still being played needs.
    """
    code = LEAGUE_CODES[competition]
    content = download(
        FOOTBALL_DATA_URL.format(season=season, code=code), RAW_DIR / "football_data" / season / f"{code}.csv", refresh
    )
    # a match only counts once it has a score
    raw = read_football_data_csv(content).dropna(subset=["FTHG", "FTAG"])

    results = pd.DataFrame({
        "competition": competition,
        "season": season,
        "date": parse_dates(raw["Date"]),
        "home_team": raw["HomeTeam"],
        "away_team": raw["AwayTeam"],
        "home_goals": raw["FTHG"].astype(int),
        "away_goals": raw["FTAG"].astype(int),
        "home_shots": raw["HS"],
        "away_shots": raw["AS"],
        "home_shots_on_target": raw["HST"],
        "away_shots_on_target": raw["AST"],
    })
    return results.join(average_odds(raw)).reset_index(drop=True)


def implied_probabilities(odds: pd.DataFrame) -> pd.DataFrame:
    """Turn decimal odds into probabilities that add up to 1.

    1 / odds is the bookmaker's probability, but they add a margin so the raw numbers sum to more than 1.
    Dividing by the row total takes the margin back out.
    """
    raw = 1 / odds
    return raw.div(raw.sum(axis=1), axis=0)


def add_bookmaker_probabilities(results: pd.DataFrame) -> pd.DataFrame:
    """Add the bookmaker's home/draw/away and over 2.5 goals probabilities next to the odds."""
    match_odds = implied_probabilities(results[["odds_home", "odds_draw", "odds_away"]])
    goals_odds = implied_probabilities(results[["odds_over", "odds_under"]])
    return results.assign(
        bookmaker_home=match_odds["odds_home"],
        bookmaker_draw=match_odds["odds_draw"],
        bookmaker_away=match_odds["odds_away"],
        bookmaker_over=goals_odds["odds_over"],
    )


def build_results() -> pd.DataFrame:
    """2015/16 results and bookmaker probabilities for every league match, with the StatsBomb match id where there is one."""
    results = pd.concat([load_football_data(competition) for competition in LEAGUE_CODES], ignore_index=True)
    results[["home_team", "away_team"]] = results[["home_team", "away_team"]].replace(TEAM_NAMES)
    results = add_bookmaker_probabilities(results)

    # every pair of teams meets once at each ground, so league + home team + away team picks out one match
    statsbomb = pd.read_parquet(MATCHES_PATH)[["match_id", "competition", "home_team", "away_team"]]
    results = results.merge(statsbomb, on=["competition", "home_team", "away_team"], how="left", validate="one_to_one")
    if results["match_id"].notna().sum() != len(statsbomb):
        raise ValueError("Some StatsBomb matches have no Football-Data.co.uk row. Check TEAM_NAMES.")
    results["match_id"] = results["match_id"].astype("Int64")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    results.to_parquet(RESULTS_PATH, index=False)
    return results


def load_results(rebuild: bool = False) -> pd.DataFrame:
    """Read the saved 2015/16 results table, building it first if it isn't there yet."""
    if rebuild or not RESULTS_PATH.exists():
        return build_results()
    return pd.read_parquet(RESULTS_PATH)


if __name__ == "__main__":
    results = build_results()
    print(f"Saved {len(results):,} results ({results['match_id'].notna().sum():,} matched to StatsBomb) to {RESULTS_PATH}")
