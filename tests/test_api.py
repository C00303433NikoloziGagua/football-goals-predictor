"""
Nikolozi Gagua - C00303433

Tests for the API. The real model is swapped for the made-up league, so nothing gets downloaded.
"""
import pytest
from fastapi.testclient import TestClient

from football_xg import api, live


@pytest.fixture
def client(model, matches, fixtures, tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LOG_PATH", tmp_path / "log.csv")
    api.app.dependency_overrides = {
        api.get_model: lambda: model,
        api.get_fixtures: lambda: live.add_bookmaker_goals(model.predict_fixtures(fixtures)),
        api.get_replay: lambda: live.track_record(matches),
    }
    yield TestClient(api.app)
    api.app.dependency_overrides = {}


def test_about(client, matches):
    body = client.get("/").json()
    assert body["leagues"] == ["Premier League"]
    assert body["matches_used"] == len(matches)


def test_teams(client):
    assert client.get("/teams").json() == {"Premier League": ["Alpha", "Bravo", "Charlie", "Delta", "Echo"]}


def test_ratings_are_sorted_best_first(client):
    body = client.get("/ratings/Premier League").json()
    overall = [team["overall"] for team in body["teams"]]
    assert overall == sorted(overall, reverse=True)
    assert len(overall) == 5
    assert body["home_advantage"] > 1


def test_unknown_league_is_rejected(client):
    assert client.get("/ratings/Bundesliga").status_code == 422


def test_predict(client):
    response = client.get("/predict", params={"league": "Premier League", "home_team": "Alpha", "away_team": "Echo"})
    body = response.json()
    assert response.status_code == 200
    assert body["model"]["home_win"] + body["model"]["draw"] + body["model"]["away_win"] == pytest.approx(1, abs=1e-3)
    assert body["home_expected_goals"] > body["away_expected_goals"]
    chances = [score["probability"] for score in body["likely_scores"]]
    assert len(chances) == 5
    assert chances == sorted(chances, reverse=True)


def test_predict_unknown_team(client):
    response = client.get("/predict", params={"league": "Premier League", "home_team": "Alpha", "away_team": "Zulu"})
    assert response.status_code == 404
    assert "Zulu" in response.json()["detail"]


def test_predict_team_against_itself(client):
    response = client.get("/predict", params={"league": "Premier League", "home_team": "Alpha", "away_team": "Alpha"})
    assert response.status_code == 400


def test_fixtures(client, fixtures):
    body = client.get("/fixtures").json()
    assert len(body) == len(fixtures)
    assert body[0]["home_team"] == "Alpha"
    assert body[0]["bookmakers"]["home_win"] == 0.7
    # the bookmakers make Alpha clear favourites, so their odds have to imply more goals for Alpha
    assert body[0]["bookmakers_home_expected_goals"] > body[0]["bookmakers_away_expected_goals"]
    assert client.get("/fixtures", params={"league": "Serie A"}).json() == []


def test_track_record(client, matches):
    body = client.get("/track-record").json()
    nothing_scored = {
        "matches": 0, "model_log_loss": None, "bookmaker_log_loss": None, "model_goals_miss": None, "bookmaker_goals_miss": None,
    }
    assert body["logged_in_advance"] == nothing_scored
    assert body["logged_late"] == nothing_scored
    assert body["season_replay"]["matches"] == (matches["season"] == "2627").sum()
    assert body["season_replay"]["model_log_loss"] < body["season_replay"]["bookmaker_log_loss"]
    assert body["season_replay"]["model_goals_miss"] < body["season_replay"]["bookmaker_goals_miss"]
