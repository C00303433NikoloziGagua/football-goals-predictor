"""
Nikolozi Gagua - C00303433

Team ratings and match predictions.
Every team gets an attack and a defence rating from a Poisson model. The Dixon-Coles adjustment then
corrects the four lowest scores (0-0, 1-0, 0-1 and 1-1), which plain Poisson gets slightly wrong.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

# scores above this many goals for one team are left out, they almost never happen
MAX_GOALS = 10


@dataclass
class Ratings:
    """Ratings for one league. A team's expected goals = exp(base + home advantage + its attack - opponent's defence)."""

    teams: pd.Index
    base: float
    home_advantage: float
    attack: np.ndarray
    defence: np.ndarray

    def expected_goals(self, home_team: pd.Series, away_team: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """Expected goals for the home side and the away side of each fixture."""
        home = self.teams.get_indexer(home_team)
        away = self.teams.get_indexer(away_team)
        # get_indexer gives -1 for a name it doesn't know, which would quietly pick the last team's rating
        if (home < 0).any() or (away < 0).any():
            unknown = sorted((set(home_team) | set(away_team)) - set(self.teams))
            raise KeyError(f"No rating for: {unknown}")
        home_expected = np.exp(self.base + self.home_advantage + self.attack[home] - self.defence[away])
        away_expected = np.exp(self.base + self.attack[away] - self.defence[home])
        return home_expected, away_expected

    def table(self) -> pd.DataFrame:
        """Attack and defence per team. 0 is the league average and higher is better for both."""
        table = pd.DataFrame({"attack": self.attack, "defence": self.defence}, index=self.teams)
        return table.assign(overall=table["attack"] + table["defence"]).sort_values("overall", ascending=False)


def fit_ratings(
    home_team: pd.Series,
    away_team: pd.Series,
    home_target: np.ndarray,
    away_target: np.ndarray,
    teams: pd.Index,
    weights: np.ndarray | None = None,
    shrinkage: float = 1.0,
) -> Ratings:
    """Fit attack and defence ratings by maximum likelihood.

    The targets are what each side "scored": real goals, xG or a mix of the two. The Poisson likelihood
    still works when the target isn't a whole number. `shrinkage` pulls every rating towards 0 (the league
    average), which stops a team getting an extreme rating from a few matches. `weights` lets recent
    matches count for more.
    """
    n_teams = len(teams)
    home = teams.get_indexer(home_team)
    away = teams.get_indexer(away_team)
    home_target = np.asarray(home_target, dtype=float)
    away_target = np.asarray(away_target, dtype=float)
    weights = np.ones(len(home)) if weights is None else np.asarray(weights, dtype=float)

    def negative_log_likelihood(params: np.ndarray) -> tuple[float, np.ndarray]:
        base, home_advantage = params[0], params[1]
        attack, defence = params[2:2 + n_teams], params[2 + n_teams:]
        log_home = base + home_advantage + attack[home] - defence[away]
        log_away = base + attack[away] - defence[home]
        home_expected, away_expected = np.exp(log_home), np.exp(log_away)

        loss = np.sum(weights * (home_expected - home_target * log_home + away_expected - away_target * log_away))
        loss += 0.5 * shrinkage * (attack @ attack + defence @ defence)

        # the gradient makes the optimiser much faster than letting it estimate the slope itself
        home_error = weights * (home_expected - home_target)
        away_error = weights * (away_expected - away_target)
        gradient = np.concatenate([
            [home_error.sum() + away_error.sum(), home_error.sum()],
            np.bincount(home, home_error, n_teams) + np.bincount(away, away_error, n_teams) + shrinkage * attack,
            -np.bincount(away, home_error, n_teams) - np.bincount(home, away_error, n_teams) + shrinkage * defence,
        ])
        return loss, gradient

    start = np.zeros(2 + 2 * n_teams)
    start[0] = np.log(np.average(np.concatenate([home_target, away_target]), weights=np.tile(weights, 2)))
    fitted = minimize(negative_log_likelihood, start, jac=True, method="L-BFGS-B").x
    return Ratings(teams, fitted[0], fitted[1], fitted[2:2 + n_teams], fitted[2 + n_teams:])


def rate_teams(
    past: pd.DataFrame,
    teams: pd.Index,
    as_of: pd.Timestamp,
    xg_weight: float = 0.0,
    shrinkage: float = 1.0,
    half_life: float = np.inf,
) -> Ratings:
    """Ratings for one league from its `past` matches.

    `xg_weight` sets what the ratings are built from: 0 is real goals, 1 is xG and anything between is a mix.
    A match played `half_life` days before `as_of` counts half as much as one played that day. The default
    half-life of infinity means old matches never count for less.
    """
    days_ago = (as_of - past["kick_off"].dt.normalize()).dt.days.to_numpy()
    weights = 0.5 ** (days_ago / half_life)

    goals = past[["home_goals", "away_goals"]].to_numpy(dtype=float)
    xg = past[["home_xg", "away_xg"]].to_numpy(dtype=float)
    # xG leaves out own goals so it adds up to a bit less than goals. Scaling it to the same total
    # keeps the predictions on the goals scale whatever the mix is.
    xg = xg * (weights @ goals).sum() / (weights @ xg).sum()
    target = xg_weight * xg + (1 - xg_weight) * goals

    return fit_ratings(past["home_team"], past["away_team"], target[:, 0], target[:, 1], teams, weights, shrinkage)


def walk_forward(
    matches: pd.DataFrame,
    start: pd.Timestamp,
    xg_weight: float = 0.0,
    shrinkage: float = 1.0,
    half_life: float = np.inf,
) -> pd.DataFrame:
    """Predict every match from `start` on, using only matches played on earlier days.

    The ratings are refitted before each match day, one league at a time. Returns both sides' expected
    goals for each predicted match, with the same index as `matches`.
    """
    predictions = []
    for _, league in matches.groupby("competition"):
        teams = pd.Index(sorted(set(league["home_team"]) | set(league["away_team"])))
        day = league["kick_off"].dt.normalize()
        for match_day in np.sort(day[day >= start].unique()):
            today = league[day == match_day]
            ratings = rate_teams(league[day < match_day], teams, match_day, xg_weight, shrinkage, half_life)
            home_expected, away_expected = ratings.expected_goals(today["home_team"], today["away_team"])
            predictions.append(
                pd.DataFrame({"home_expected": home_expected, "away_expected": away_expected}, index=today.index)
            )
    return pd.concat(predictions).reindex(matches.index[matches["kick_off"] >= start])


def low_score_adjustment(home_goals, away_goals, home_expected, away_expected, rho: float) -> np.ndarray:
    """Dixon and Coles' tau: what to multiply the plain Poisson probability of each score by."""
    home_goals, away_goals = np.asarray(home_goals), np.asarray(away_goals)
    tau = np.ones(len(home_goals))
    tau = np.where((home_goals == 0) & (away_goals == 0), 1 - home_expected * away_expected * rho, tau)
    tau = np.where((home_goals == 0) & (away_goals == 1), 1 + home_expected * rho, tau)
    tau = np.where((home_goals == 1) & (away_goals == 0), 1 + away_expected * rho, tau)
    tau = np.where((home_goals == 1) & (away_goals == 1), 1 - rho, tau)
    return tau


def fit_rho(home_goals, away_goals, home_expected, away_expected) -> float:
    """The rho that makes the real scores most likely, given each match's expected goals."""
    home_expected, away_expected = np.asarray(home_expected), np.asarray(away_expected)

    def negative_log_likelihood(rho: float) -> float:
        return -np.log(low_score_adjustment(home_goals, away_goals, home_expected, away_expected, rho)).sum()

    # outside these limits the adjustment would turn a probability negative for the highest-scoring fixtures
    lowest = -1 / max(home_expected.max(), away_expected.max())
    highest = min(1.0, 1 / (home_expected * away_expected).max())
    return float(minimize_scalar(negative_log_likelihood, bounds=(0.99 * lowest, 0.99 * highest), method="bounded").x)


def score_matrix(home_expected, away_expected, rho: float = 0.0, max_goals: int = MAX_GOALS) -> np.ndarray:
    """Probability of every score line. result[m, i, j] is the chance that match m ends i-j (home goals first)."""
    home_expected = np.atleast_1d(np.asarray(home_expected, dtype=float))
    away_expected = np.atleast_1d(np.asarray(away_expected, dtype=float))
    goals = np.arange(max_goals + 1)

    home_chance = poisson.pmf(goals[None, :], home_expected[:, None])
    away_chance = poisson.pmf(goals[None, :], away_expected[:, None])
    scores = home_chance[:, :, None] * away_chance[:, None, :]

    scores[:, 0, 0] *= 1 - home_expected * away_expected * rho
    scores[:, 0, 1] *= 1 + home_expected * rho
    scores[:, 1, 0] *= 1 + away_expected * rho
    scores[:, 1, 1] *= 1 - rho
    # dividing by the total makes up for the scores above max_goals that were left out
    return scores / scores.sum(axis=(1, 2), keepdims=True)


def outcome_probabilities(home_expected, away_expected, rho: float = 0.0, index=None) -> pd.DataFrame:
    """Home win, draw, away win and over 2.5 goals probabilities for each match."""
    scores = score_matrix(home_expected, away_expected, rho)
    goals = np.arange(scores.shape[1])
    margin = goals[:, None] - goals[None, :]
    total = goals[:, None] + goals[None, :]
    return pd.DataFrame(
        {
            "home": scores[:, margin > 0].sum(axis=1),
            "draw": scores[:, margin == 0].sum(axis=1),
            "away": scores[:, margin < 0].sum(axis=1),
            "over": scores[:, total > 2.5].sum(axis=1),
        },
        index=index,
    )


def implied_expected_goals(probabilities: pd.DataFrame, rho: float = 0.0, steps: int = 30) -> pd.DataFrame:
    """The expected goals that home/draw/away/over 2.5 probabilities imply for each match.

    Bookmakers don't publish expected goals, but their odds contain them. For every match this finds the two
    expected goals whose score probabilities come closest to the four probabilities given (least squares).
    A match without home/draw/away probabilities gets no answer, and a missing over 2.5 is left out of the fit.
    """
    target = probabilities[["home", "draw", "away", "over"]].to_numpy(dtype=float)
    known = ~np.isnan(target)
    target = np.where(known, target, 0.0)
    # work with the log of the expected goals so they can't go below zero, and start every match at 1.5 - 1.2
    log_goals = np.log(np.tile([1.5, 1.2], (len(target), 1)))

    def miss(log_goals: np.ndarray) -> np.ndarray:
        model = outcome_probabilities(np.exp(log_goals[:, 0]), np.exp(log_goals[:, 1]), rho).to_numpy()
        return (model - target) * known

    nudge = 1e-4
    home_side, away_side = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    for _ in range(steps):
        current = miss(log_goals)
        # how much each probability moves when one side's expected goals move a little
        home_slope = (miss(log_goals + nudge * home_side) - miss(log_goals - nudge * home_side)) / (2 * nudge)
        away_slope = (miss(log_goals + nudge * away_side) - miss(log_goals - nudge * away_side)) / (2 * nudge)
        # Gauss-Newton step: every match is its own least squares problem with two unknowns, solved by hand
        a, b, c = (home_slope**2).sum(axis=1), (home_slope * away_slope).sum(axis=1), (away_slope**2).sum(axis=1)
        d, e = (home_slope * current).sum(axis=1), (away_slope * current).sum(axis=1)
        size = a * c - b * b + 1e-12
        step = np.column_stack([(c * d - b * e) / size, (a * e - b * d) / size])
        log_goals -= np.clip(step, -0.5, 0.5)

    implied = np.exp(log_goals)
    implied[~known[:, :3].all(axis=1)] = np.nan
    return pd.DataFrame(implied, columns=["home_expected", "away_expected"], index=probabilities.index)
