"""
Nikolozi Gagua - C00303433

Downloads StatsBomb open data and turns the shot events into tidy tables.
Run `python -m football_xg.data` from the project root to build the dataset.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SHOTS_PATH = PROCESSED_DIR / "shots.parquet"
MATCHES_PATH = PROCESSED_DIR / "matches.parquet"
PLAYERS_PATH = PROCESSED_DIR / "players.parquet"

# (competition_id, season_id). 2015/16 is the only season in the open data with complete leagues.
# The 2015/16 Bundesliga file only has 34 matches, so it's left out to avoid leaning on one club's games.
FULL_SEASONS_2015_16 = {
    "Premier League": (2, 27),
    "La Liga": (11, 27),
    "Serie A": (12, 27),
    "Ligue 1": (7, 27),
}

FEET = ["Left Foot", "Right Foot"]
# a player needs this many passes before I trust which foot they prefer
MIN_PASSES_FOR_FOOT = 50
# share of passes with one foot needed to call it their preferred foot, anything less counts as two-footed
PREFERRED_FOOT_SHARE = 0.65


def _download_json(url: str, retries: int = 3) -> list | dict:
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            if attempt == retries:
                raise
            time.sleep(2 * attempt)


def load_matches(competition_id: int, season_id: int) -> pd.DataFrame:
    """One row per match, with the final score and kick-off time."""
    cache = RAW_DIR / "matches" / f"{competition_id}_{season_id}.json"
    if cache.exists():
        matches = json.loads(cache.read_text(encoding="utf-8"))
    else:
        matches = _download_json(f"{BASE_URL}/matches/{competition_id}/{season_id}.json")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(matches), encoding="utf-8")

    rows = []
    for match in matches:
        kick_off = match.get("kick_off") or "00:00:00.000"
        rows.append({
            "match_id": match["match_id"],
            "competition": match["competition"]["competition_name"],
            "match_week": match.get("match_week"),
            "kick_off": pd.to_datetime(f"{match['match_date']} {kick_off}"),
            "home_team": match["home_team"]["home_team_name"],
            "away_team": match["away_team"]["away_team_name"],
            "home_team_id": match["home_team"]["home_team_id"],
            "away_team_id": match["away_team"]["away_team_id"],
            "home_score": match["home_score"],
            "away_score": match["away_score"],
        })
    return pd.DataFrame(rows)


def _shots_cache(match_id: int) -> Path:
    return RAW_DIR / "shots" / f"{match_id}.json"


def _pass_feet_cache(match_id: int) -> Path:
    return RAW_DIR / "pass_feet" / f"{match_id}.json"


def _count_pass_feet(events: list[dict]) -> dict[str, dict[str, int]]:
    """How many passes each player hit with each foot, keyed by player id."""
    counts = {}
    for event in events:
        if event["type"]["name"] != "Pass":
            continue
        foot = event["pass"].get("body_part", {}).get("name")
        if foot in FEET:
            player = counts.setdefault(str(event["player"]["id"]), dict.fromkeys(FEET, 0))
            player[foot] += 1
    return counts


def _cache_match(match_id: int) -> None:
    """Download one match's events and keep only the shots and the pass-foot counts.

    The full event files are ~3MB each, so they don't get saved.
    """
    events = _download_json(f"{BASE_URL}/events/{match_id}.json")
    shots = [event for event in events if event["type"]["name"] == "Shot"]
    for path, content in [(_shots_cache(match_id), shots), (_pass_feet_cache(match_id), _count_pass_feet(events))]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content), encoding="utf-8")


def load_match_shots(match_id: int) -> list[dict]:
    """Shot events for one match."""
    if not _shots_cache(match_id).exists():
        _cache_match(match_id)
    return json.loads(_shots_cache(match_id).read_text(encoding="utf-8"))


def load_match_pass_feet(match_id: int) -> dict[str, dict[str, int]]:
    """Passes per foot for every player in one match."""
    if not _pass_feet_cache(match_id).exists():
        _cache_match(match_id)
    return json.loads(_pass_feet_cache(match_id).read_text(encoding="utf-8"))


def _slim_freeze_frame(freeze_frame: list[dict]) -> str:
    # just keep what the features need, names and ids make the file much bigger
    players = [
        {
            "x": player["location"][0],
            "y": player["location"][1],
            "teammate": player["teammate"],
            "keeper": player.get("position", {}).get("name") == "Goalkeeper",
        }
        for player in freeze_frame
    ]
    return json.dumps(players)


def flatten_shot(event: dict, match_id: int) -> dict:
    """Turn one nested StatsBomb shot event into a flat row."""
    shot = event["shot"]
    x, y = event["location"][:2]
    return {
        "match_id": match_id,
        "shot_id": event["id"],
        "period": event["period"],
        "minute": event["minute"],
        "second": event["second"],
        "team_id": event["team"]["id"],
        "team": event["team"]["name"],
        "player_id": event["player"]["id"],
        "player": event["player"]["name"],
        "x": x,
        "y": y,
        "play_pattern": event["play_pattern"]["name"],
        "shot_type": shot["type"]["name"],
        "body_part": shot["body_part"]["name"],
        "technique": shot["technique"]["name"],
        "under_pressure": event.get("under_pressure", False),
        "first_time": shot.get("first_time", False),
        "one_on_one": shot.get("one_on_one", False),
        "open_goal": shot.get("open_goal", False),
        "follows_dribble": shot.get("follows_dribble", False),
        "aerial_won": shot.get("aerial_won", False),
        "statsbomb_xg": shot.get("statsbomb_xg"),
        "outcome": shot["outcome"]["name"],
        "freeze_frame": _slim_freeze_frame(shot.get("freeze_frame", [])),
    }


def preferred_feet(pass_feet: pd.DataFrame) -> pd.DataFrame:
    """Each player's preferred foot, worked out from the passes they hit over the season.

    StatsBomb doesn't record footedness, but someone who plays most of their passes with their left is left-footed.
    'Both' means two-footed, and it's left empty when a player hasn't made enough passes to tell.
    """
    players = pass_feet.groupby("player_id")[FEET].sum()
    total_passes = players.sum(axis=1)
    left_share = players["Left Foot"] / total_passes

    players["preferred_foot"] = np.select(
        [left_share >= PREFERRED_FOOT_SHARE, left_share <= 1 - PREFERRED_FOOT_SHARE],
        FEET,
        default="Both",
    )
    players["preferred_foot"] = players["preferred_foot"].where(total_passes >= MIN_PASSES_FOR_FOOT)
    return players.reset_index()


def _download_all_matches(match_ids: list[int], workers: int) -> dict[int, tuple[list[dict], dict]]:
    def fetch(match_id):
        return load_match_shots(match_id), load_match_pass_feet(match_id)

    by_match = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch, match_id): match_id for match_id in match_ids}
        for done, future in enumerate(as_completed(futures), start=1):
            by_match[futures[future]] = future.result()
            if done % 200 == 0 or done == len(futures):
                print(f"  {done}/{len(futures)} matches")
    return by_match


def build_datasets(
    competitions: dict[str, tuple[int, int]] = FULL_SEASONS_2015_16,
    workers: int = 16,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download everything, build the shots, matches and players tables and save them as parquet."""
    matches = pd.concat(
        [load_matches(comp_id, season_id) for comp_id, season_id in competitions.values()],
        ignore_index=True,
    )
    print(f"Fetching {len(matches)} matches")
    by_match = _download_all_matches(matches["match_id"].tolist(), workers)

    pass_feet = pd.DataFrame([
        {"match_id": match_id, "player_id": int(player_id), **feet}
        for match_id, (_, feet_by_player) in by_match.items()
        for player_id, feet in feet_by_player.items()
    ])
    players = preferred_feet(pass_feet)

    shots = pd.DataFrame([
        flatten_shot(event, match_id)
        for match_id, (events, _) in by_match.items()
        for event in events
    ])
    shots = shots.merge(
        matches[["match_id", "competition", "kick_off", "home_team", "away_team", "home_team_id", "away_team_id"]],
        on="match_id",
        how="left",
    )
    shots = shots.merge(players[["player_id", "preferred_foot"]], on="player_id", how="left")

    # the event files shorten some team names (Marseille and Caen in 20 Ligue 1 matches), so I match teams
    # by id and take the name from the match list. Otherwise one team ends up under two names.
    shots["is_home"] = shots["team_id"] == shots["home_team_id"]
    if not (shots["is_home"] | (shots["team_id"] == shots["away_team_id"])).all():
        raise ValueError("Found a shot by a team that isn't playing in the match.")
    shots["team"] = shots["home_team"].where(shots["is_home"], shots["away_team"])
    shots = shots.drop(columns=["team_id", "home_team_id", "away_team_id"])

    shots["is_goal"] = (shots["outcome"] == "Goal").astype(int)
    shots = shots.sort_values(["kick_off", "match_id", "period", "minute", "second"])
    shots = shots.reset_index(drop=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    shots.to_parquet(SHOTS_PATH, index=False)
    matches.to_parquet(MATCHES_PATH, index=False)
    players.to_parquet(PLAYERS_PATH, index=False)
    return shots, matches


def load_datasets(rebuild: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the saved parquet files, building them first if they aren't there yet."""
    if rebuild or not (SHOTS_PATH.exists() and MATCHES_PATH.exists()):
        return build_datasets()
    return pd.read_parquet(SHOTS_PATH), pd.read_parquet(MATCHES_PATH)


if __name__ == "__main__":
    shots, matches = build_datasets()
    print(f"Saved {len(shots):,} shots from {len(matches):,} matches to {PROCESSED_DIR}")
