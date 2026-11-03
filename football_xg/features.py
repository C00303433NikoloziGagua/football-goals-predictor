"""
Nikolozi Gagua - C00303433

Feature engineering for the xG model.
StatsBomb pitch coordinates are 120 x 80 yards and the shooting team always attacks towards x = 120.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from football_xg.data import FEET

GOAL_X = 120.0
GOAL_CENTRE_Y = 40.0
LEFT_POST_Y = 36.0
RIGHT_POST_Y = 44.0
GOAL_WIDTH = RIGHT_POST_Y - LEFT_POST_Y
CLOSE_DEFENDER_YARDS = 3.0

NUMERIC_FEATURES = ["distance", "angle", "opponents_in_cone", "opponents_close", "keeper_distance"]
CATEGORICAL_FEATURES = ["body_part", "technique", "shot_type", "play_pattern"]
STATSBOMB_FLAGS = ["under_pressure", "first_time", "one_on_one", "open_goal", "follows_dribble", "aerial_won"]
BOOLEAN_FEATURES = STATSBOMB_FLAGS + ["weak_foot"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES

# plain-English names for charts and tables
FEATURE_LABELS = {
    "distance": "Distance to goal",
    "angle": "Angle to goal",
    "opponents_in_cone": "Defenders in the way",
    "opponents_close": "Defenders within 3 yards",
    "keeper_distance": "Keeper's distance from goal",
    "body_part": "Body part",
    "technique": "Technique",
    "shot_type": "Shot type",
    "play_pattern": "Type of attack",
    "under_pressure": "Under pressure",
    "first_time": "First-time shot",
    "one_on_one": "One on one",
    "open_goal": "Open goal",
    "follows_dribble": "After a dribble",
    "aerial_won": "Won the header",
    "weak_foot": "Weaker foot",
}


def shot_distance(x, y):
    """Distance in yards from (x, y) to the centre of the goal."""
    return np.hypot(GOAL_X - np.asarray(x), GOAL_CENTRE_Y - np.asarray(y))


def shot_angle(x, y):
    """Angle in radians between the two posts as seen from the shot. Bigger angle = more goal to aim at."""
    dx = GOAL_X - np.asarray(x)
    dy = GOAL_CENTRE_Y - np.asarray(y)
    half_width = GOAL_WIDTH / 2
    # arctan2 keeps the angle right for shots from really tight positions near the goal line,
    # the clip handles the odd shot logged a fraction past the line
    angle = np.arctan2(GOAL_WIDTH * dx, dx**2 + dy**2 - half_width**2)
    return np.clip(angle, 0, np.pi)


def _cross(ax, ay, bx, by, px, py):
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def _inside_cone(shot_x: float, shot_y: float, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Which points sit inside the triangle between the shooter and the two posts."""
    d1 = _cross(shot_x, shot_y, GOAL_X, LEFT_POST_Y, px, py)
    d2 = _cross(GOAL_X, LEFT_POST_Y, GOAL_X, RIGHT_POST_Y, px, py)
    d3 = _cross(GOAL_X, RIGHT_POST_Y, shot_x, shot_y, px, py)
    has_negative = (d1 < 0) | (d2 < 0) | (d3 < 0)
    has_positive = (d1 > 0) | (d2 > 0) | (d3 > 0)
    return ~(has_negative & has_positive)


def freeze_frame_features(shot_x: float, shot_y: float, freeze_frame: str) -> dict:
    """Features from where the other players were at the moment of the shot."""
    players = json.loads(freeze_frame)
    if not players:
        return {"opponents_in_cone": np.nan, "opponents_close": np.nan, "keeper_distance": np.nan}

    opponents = [player for player in players if not player["teammate"]]
    outfield = [player for player in opponents if not player["keeper"]]
    keeper = next((player for player in opponents if player["keeper"]), None)

    px = np.array([player["x"] for player in outfield], dtype=float)
    py = np.array([player["y"] for player in outfield], dtype=float)
    distance_to_shooter = np.hypot(px - shot_x, py - shot_y)

    return {
        "opponents_in_cone": int(_inside_cone(shot_x, shot_y, px, py).sum()),
        "opponents_close": int((distance_to_shooter <= CLOSE_DEFENDER_YARDS).sum()),
        # no keeper in the frame usually means the keeper is way off the line (or it's an open goal)
        "keeper_distance": float(shot_distance(keeper["x"], keeper["y"])) if keeper else np.nan,
    }


def build_features(shots: pd.DataFrame) -> pd.DataFrame:
    """Model-ready feature table with one row per shot, using the same index as `shots`."""
    features = pd.DataFrame(index=shots.index)
    features["distance"] = shot_distance(shots["x"], shots["y"])
    features["angle"] = shot_angle(shots["x"], shots["y"])

    frame_features = pd.DataFrame(
        [
            freeze_frame_features(x, y, frame)
            for x, y, frame in zip(shots["x"], shots["y"], shots["freeze_frame"], strict=True)
        ],
        index=shots.index,
    )
    features = features.join(frame_features)

    # left vs right foot doesn't tell us much without knowing the player's stronger foot
    features["body_part"] = shots["body_part"].replace({"Left Foot": "Foot", "Right Foot": "Foot"})
    features["technique"] = shots["technique"]
    features["shot_type"] = shots["shot_type"]
    features["play_pattern"] = shots["play_pattern"]
    for column in STATSBOMB_FLAGS:
        features[column] = shots[column].astype(int)
    features["weak_foot"] = weak_foot(shots)

    return features[FEATURES]


def weak_foot(shots: pd.DataFrame) -> pd.Series:
    """1 when the shot was hit with the player's weaker foot.

    Headers, two-footed players and players without enough passes to tell all count as 0.
    """
    one_footed = shots["preferred_foot"].isin(FEET)
    hit_with_foot = shots["body_part"].isin(FEET)
    return (one_footed & hit_with_foot & (shots["body_part"] != shots["preferred_foot"])).astype(int)


def typical_shots_at(x, y, reference: pd.DataFrame) -> pd.DataFrame:
    """Feature rows for an ordinary open-play shot with the foot at each (x, y).

    Only the location changes. The freeze-frame features are set to their median in `reference`.
    """
    shots = pd.DataFrame({"distance": shot_distance(x, y), "angle": shot_angle(x, y)})
    for column in ["opponents_in_cone", "opponents_close", "keeper_distance"]:
        shots[column] = reference[column].median()
    shots["body_part"] = "Foot"
    shots["technique"] = "Normal"
    shots["shot_type"] = "Open Play"
    shots["play_pattern"] = "Regular Play"
    for column in BOOLEAN_FEATURES:
        shots[column] = 0
    return shots[FEATURES]
