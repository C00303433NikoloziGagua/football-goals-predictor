"""
Nikolozi Gagua - C00303433

Tests for the team ratings and the score probabilities.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson

from football_xg.match_model import implied_expected_goals, outcome_probabilities, rate_teams, score_matrix, walk_forward


@pytest.fixture(scope="module")
def ratings(matches):
    teams = pd.Index(sorted(set(matches["home_team"])))
    return rate_teams(matches, teams, matches["date"].max())


def test_score_matrix_adds_up_to_one():
    scores = score_matrix([1.4, 0.3, 3.2], [1.1, 2.0, 0.4], rho=-0.05)
    assert scores.shape == (3, 11, 11)
    assert np.allclose(scores.sum(axis=(1, 2)), 1)


def test_score_matrix_is_plain_poisson_without_the_adjustment():
    scores = score_matrix(1.4, 1.1)[0]
    # leaving out the scores above 10 goals changes the numbers by far less than this
    assert scores[2, 1] == pytest.approx(poisson.pmf(2, 1.4) * poisson.pmf(1, 1.1), abs=1e-6)


def test_outcome_probabilities_add_up_to_one():
    probabilities = outcome_probabilities([1.4, 0.3, 3.2], [1.1, 2.0, 0.4], rho=-0.05)
    assert np.allclose(probabilities[["home", "draw", "away"]].sum(axis=1), 1)
    assert probabilities["over"].between(0, 1).all()


def test_even_match_gives_both_sides_the_same_chance():
    probabilities = outcome_probabilities([1.3], [1.3]).iloc[0]
    assert probabilities["home"] == pytest.approx(probabilities["away"])


def test_stronger_side_is_the_favourite():
    probabilities = outcome_probabilities([2.0], [0.8]).iloc[0]
    assert probabilities["home"] > probabilities["draw"] > probabilities["away"]


def test_negative_rho_adds_draws():
    plain = outcome_probabilities([1.3], [1.1]).iloc[0]
    adjusted = outcome_probabilities([1.3], [1.1], rho=-0.1).iloc[0]
    assert adjusted["draw"] > plain["draw"]


def test_ratings_find_the_best_and_the_worst_team(ratings):
    table = ratings.table()
    assert table.index[0] == "Alpha"
    assert table.index[-1] == "Echo"


def test_ratings_find_home_advantage(ratings):
    assert ratings.home_advantage > 0


def test_shrinkage_pulls_the_ratings_together(matches, ratings):
    tight = rate_teams(matches, ratings.teams, matches["date"].max(), shrinkage=50).table()
    assert tight["overall"].abs().sum() < ratings.table()["overall"].abs().sum()


def test_unknown_team_is_an_error(ratings):
    with pytest.raises(KeyError, match="Zulu"):
        ratings.expected_goals(pd.Series(["Alpha"]), pd.Series(["Zulu"]))


def test_walk_forward_never_sees_the_matches_it_predicts(matches):
    start = matches.loc[matches["season"] == "2627", "kick_off"].min()
    before = walk_forward(matches, start, xg_weight=0.5)

    # rewrite the results of the last 5 match days. If a result leaked into its own prediction,
    # or into an earlier one, a prediction up to the first rewritten day would move
    first_rewritten = np.sort(matches["kick_off"].unique())[-5]
    changed = matches.copy()
    late = changed["kick_off"] >= first_rewritten
    changed.loc[late, ["home_goals", "away_goals", "home_xg", "away_xg"]] = 9
    after = walk_forward(changed, start, xg_weight=0.5)

    safe = matches.index[(matches["kick_off"] >= start) & (matches["kick_off"] <= first_rewritten)]
    pd.testing.assert_frame_equal(before.loc[safe], after.loc[safe])
    # the days after that do see rewritten results, so those predictions have to change
    assert not np.allclose(before.drop(safe), after.drop(safe))


def test_implied_expected_goals_undo_the_score_model():
    home, away = np.array([0.6, 1.4, 2.8]), np.array([2.2, 1.1, 0.5])
    probabilities = outcome_probabilities(home, away, rho=-0.03)
    implied = implied_expected_goals(probabilities, rho=-0.03)
    assert np.allclose(implied["home_expected"], home, atol=1e-6)
    assert np.allclose(implied["away_expected"], away, atol=1e-6)


def test_implied_expected_goals_with_missing_probabilities():
    probabilities = outcome_probabilities(np.array([1.8, 1.8]), np.array([0.9, 0.9]))
    probabilities.loc[0, "over"] = np.nan
    probabilities.loc[1, "home"] = np.nan
    implied = implied_expected_goals(probabilities)
    # home/draw/away are enough to find the two expected goals, but without them there is no answer
    assert implied.loc[0].to_numpy() == pytest.approx([1.8, 0.9], abs=1e-6)
    assert implied.loc[1].isna().all()
