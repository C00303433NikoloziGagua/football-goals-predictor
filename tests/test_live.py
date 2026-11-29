"""
Nikolozi Gagua - C00303433

Tests for the live predictions and the prediction log.
"""
import numpy as np
import pandas as pd
import pytest

from football_xg import live


def test_shot_count_xg():
    xg = live.shot_count_xg(pd.Series([10]), pd.Series([4])).iloc[0]
    assert xg == pytest.approx(4 * live.XG_PER_SHOT_ON_TARGET + 6 * live.XG_PER_SHOT_OFF_TARGET)


def test_match_without_shot_counts_falls_back_to_goals(matches):
    raw = matches.head(2).drop(columns=["home_xg", "away_xg", "kick_off"]).copy()
    raw["home_shots"] = raw["home_shots"].astype(float)
    raw.loc[raw.index[0], "home_shots"] = np.nan
    prepared = live.prepare_matches(raw)
    assert prepared["home_xg"].iloc[0] == prepared["home_goals"].iloc[0]
    assert prepared["home_xg"].notna().all()


def test_model_only_uses_matches_before_its_date(matches):
    halfway = matches["date"].median()
    model = live.LiveModel.fit(matches, halfway)
    assert model.matches["date"].max() < halfway


def test_predicted_fixtures_have_probabilities(model, fixtures):
    predicted = model.predict_fixtures(fixtures)
    assert len(predicted) == len(fixtures)
    assert np.allclose(predicted[["home", "draw", "away"]].sum(axis=1), 1)
    # Alpha at home to Echo, then Echo at home to Alpha
    assert predicted["home"].iloc[0] > 0.5
    assert predicted["away"].iloc[2] > 0.5


def test_single_prediction_has_the_full_score_grid(model):
    prediction = model.predict("Premier League", "Alpha", "Echo")
    assert prediction["scores"].sum() == pytest.approx(1)
    assert prediction["home_expected"] > prediction["away_expected"]


def test_fixtures_with_a_result_are_not_upcoming(matches, fixtures):
    played = matches.tail(1)[live.MATCH_KEY].assign(time="15:00")
    listed = pd.concat([fixtures, played], ignore_index=True)
    assert len(live.not_played_yet(listed, matches)) == len(fixtures)


def test_replay_predicts_every_match_of_the_season(matches):
    expected = live.replay_season(matches, "2627")
    assert len(expected) == (matches["season"] == "2627").sum()
    assert expected.notna().all().all()


def test_track_record_scores_the_model_and_the_bookmakers(matches):
    record = live.track_record(matches)
    assert set(record["season"]) == {"2627"}
    assert (record["model_log_loss"] > 0).all()
    # the made-up odds are the same for every match, so a model that knows the teams has to beat them
    assert record["model_log_loss"].mean() < record["bookmaker_log_loss"].mean()
    assert record["model_goals_miss"].mean() < record["bookmaker_goals_miss"].mean()


def test_bookmaker_goals_follow_their_probabilities(fixtures):
    goals = live.add_bookmaker_goals(fixtures)
    # the bookmakers have the home team at 70% in the first fixture and the away team at 70% in the last
    assert goals["bookmaker_home_expected"].iloc[0] > goals["bookmaker_away_expected"].iloc[0]
    assert goals["bookmaker_home_expected"].iloc[2] < goals["bookmaker_away_expected"].iloc[2]
    assert list(live.add_bookmaker_goals(fixtures.head(0)).columns[-2:]) == live.BOOKMAKER_GOALS


def test_log_only_takes_fixtures_after_today(model, fixtures, tmp_path):
    path = tmp_path / "log.csv"
    added = live.log_predictions(model.predict_fixtures(fixtures), model.as_of, path)
    log = live.read_log(path)
    assert added == 1
    assert list(log["home_team"]) == ["Echo"]
    assert list(log.columns) == live.LOG_COLUMNS


def test_log_keeps_the_first_prediction(model, fixtures, tmp_path):
    path = tmp_path / "log.csv"
    predictions = model.predict_fixtures(fixtures)
    live.log_predictions(predictions, model.as_of, path)
    first = live.read_log(path)

    # a later run with different numbers must not replace or repeat what is already there
    later = predictions.assign(home=0.99)
    assert live.log_predictions(later, model.as_of, path) == 0
    pd.testing.assert_frame_equal(live.read_log(path), first)


def test_log_grows_when_new_fixtures_are_listed(model, fixtures, tmp_path):
    path = tmp_path / "log.csv"
    predictions = model.predict_fixtures(fixtures)
    live.log_predictions(predictions, model.as_of, path)
    # looked at from two days earlier, all three fixtures are still to come and one is already logged
    assert live.log_predictions(predictions, model.as_of - pd.Timedelta(days=2), path) == 2
    assert len(live.read_log(path)) == 3


def test_logged_predictions_are_scored_once_the_result_is_in(model, matches, fixtures, tmp_path):
    path = tmp_path / "log.csv"
    live.log_predictions(model.predict_fixtures(fixtures), model.as_of, path)
    assert live.scored_log(matches, path).empty

    logged = live.read_log(path)
    result = logged[live.MATCH_KEY].assign(home_goals=0, away_goals=3)
    scored = live.scored_log(pd.concat([matches, result], ignore_index=True), path)
    assert list(scored["outcome"]) == ["away"]
    assert scored["model_log_loss"].iloc[0] == pytest.approx(-np.log(logged["away"].iloc[0]))
    assert scored["bookmaker_log_loss"].iloc[0] == pytest.approx(-np.log(0.70))


def test_late_fixtures_are_the_started_ones_the_data_knows_nothing_about(model, matches, fixtures):
    # Alpha v Echo is dated the same day as the last result, so the data has already reached its day
    late = live.late_fixtures(fixtures, matches, model.as_of)
    assert list(late["home_team"]) == ["Bravo"]
    # a day later Echo v Alpha has kicked off as well
    a_day_later = live.late_fixtures(fixtures, matches, model.as_of + pd.Timedelta(days=1))
    assert list(a_day_later["home_team"]) == ["Bravo", "Echo"]


def test_a_fixture_with_a_result_is_never_late(model, matches, fixtures):
    result = fixtures.iloc[[1]][live.MATCH_KEY].assign(home_goals=1, away_goals=0)
    with_result = pd.concat([matches, result], ignore_index=True)
    assert live.late_fixtures(fixtures, with_result, model.as_of).empty


def test_late_predictions_are_logged_and_scored_apart(model, matches, fixtures, tmp_path):
    path = tmp_path / "log.csv"
    live.log_predictions(model.predict_fixtures(fixtures), model.as_of, path)
    started = model.predict_fixtures(live.late_fixtures(fixtures, matches, model.as_of))
    assert live.log_predictions(started, model.as_of, path, late=True) == 1

    log = live.read_log(path)
    assert list(log["home_team"]) == ["Echo", "Bravo"]
    assert list(live.logged_in_advance(log)) == [True, False]

    results = log[live.MATCH_KEY].assign(home_goals=2, away_goals=1)
    scored = live.scored_log(pd.concat([matches, results], ignore_index=True), path)
    assert list(scored["home_team"]) == ["Bravo", "Echo"]
    assert list(scored["in_advance"]) == [False, True]


def test_no_log_file_means_nothing_scored(matches, tmp_path):
    assert live.read_log(tmp_path / "missing.csv").empty
    assert live.scored_log(matches, tmp_path / "missing.csv").empty
