"""
Nikolozi Gagua - C00303433

The dashboard: the coming fixtures, a match predictor, the team ratings and the track record.
Run `python -m streamlit run dashboard.py` from the project root.
"""
from __future__ import annotations

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from football_xg import live, plots
from football_xg.results import LEAGUE_CODES

MODEL_COLOUR, BOOKMAKER_COLOUR = plots.SERIES_COLOURS[:2]
PERCENT = st.column_config.NumberColumn(format="%d%%")

st.set_page_config(page_title="Football Goals Predictor", page_icon="⚽", layout="wide")


@st.cache_resource(ttl="6h", show_spinner="Getting the latest results...")
def load() -> tuple[live.LiveModel, pd.DataFrame, pd.DataFrame]:
    """Download the latest data, fit the model, predict the fixtures and replay the season. Redone every 6 hours."""
    model = live.LiveModel.load(refresh=True)
    return model, model.upcoming(refresh=True), live.track_record(model.matches)


def percentages(table: pd.DataFrame, columns: list[str], names: list[str]) -> pd.DataFrame:
    """Probability columns as whole percentages under the names the tables show."""
    return (100 * table[columns]).round().set_axis(names, axis=1)


def goals_pair(table: pd.DataFrame, home: str, away: str) -> pd.Series:
    """Both sides' expected goals as text, like "1.4 - 0.9"."""
    return table[home].map("{:.1f}".format) + " - " + table[away].map("{:.1f}".format)


def show_fixtures(fixtures: pd.DataFrame) -> None:
    if fixtures.empty:
        st.info("Football-Data.co.uk has no fixtures listed for this league in the next few days.")
        return

    table = pd.concat([
        pd.DataFrame({
            "Date": fixtures["date"].dt.strftime("%a %d %b"),
            "Kick-off": fixtures["time"],
            "Home": fixtures["home_team"],
            "Away": fixtures["away_team"],
            "Expected goals": goals_pair(fixtures, "home_expected", "away_expected"),
            "Bookmakers: expected goals": goals_pair(fixtures, *live.BOOKMAKER_GOALS),
        }),
        percentages(fixtures, ["home", "draw", "away"], ["Home win", "Draw", "Away win"]),
        percentages(fixtures, live.BOOKMAKER_COLUMNS[:3], ["Bookmakers: home win", "Bookmakers: draw", "Bookmakers: away win"]),
    ], axis=1)
    st.dataframe(table, hide_index=True, column_config=dict.fromkeys(table.columns[6:], PERCENT))
    st.caption(
        "Home win, Draw and Away win are my model's probabilities. The bookmakers' are the average odds on "
        "Football-Data.co.uk with their margin taken out. Bookmakers don't publish expected goals, so theirs are "
        "the ones their odds imply. Kick-off times are UK time."
    )


def show_predictor(model: live.LiveModel, league: str) -> None:
    teams = model.current_teams(league)
    left, right = st.columns(2)
    home_team = left.selectbox("Home team", teams, index=0, key=f"home {league}")
    away_team = right.selectbox("Away team", teams, index=1, key=f"away {league}")
    if home_team == away_team:
        st.warning("Pick two different teams.")
        return

    prediction = model.predict(league, home_team, away_team)
    tiles = st.columns(5)
    tiles[0].metric(f"{home_team} win", f"{prediction['home']:.0%}")
    tiles[1].metric("Draw", f"{prediction['draw']:.0%}")
    tiles[2].metric(f"{away_team} win", f"{prediction['away']:.0%}")
    tiles[3].metric("Expected goals", f"{prediction['home_expected']:.2f} - {prediction['away_expected']:.2f}")
    tiles[4].metric("Over 2.5 goals", f"{prediction['over']:.0%}")

    scores = prediction["scores"]
    grid, likely = st.columns([3, 2])
    with grid:
        st.subheader("Chance of every score")
        plots.set_style()
        fig, ax = plt.subplots(figsize=(5.4, 4.7))
        plots.plot_score_grid(scores, home_team, away_team, ax=ax)
        st.pyplot(fig, width="content")
        plt.close(fig)
    with likely:
        st.subheader("Most likely scores")
        home_goals, away_goals = np.unravel_index(np.argsort(scores, axis=None)[::-1][:8], scores.shape)
        st.dataframe(
            pd.DataFrame({
                "Score": [f"{home}-{away}" for home, away in zip(home_goals, away_goals)],
                "Chance": (100 * scores[home_goals, away_goals]).round(),
            }),
            hide_index=True,
            width="content",
            column_config={"Chance": PERCENT},
        )


def rating_bars(table: pd.DataFrame, part: str, title: str) -> alt.LayerChart:
    """One bar per team for its attack or its defence rating, in the order of the overall rating."""
    # both charts get the same scale, wide enough for the biggest rating in either
    limit = np.ceil(table[["attack", "defence"]].abs().max().max() * 5) / 5
    bars = (
        alt.Chart(table.reset_index(names="team"))
        .mark_bar(color=MODEL_COLOUR, size=12, cornerRadiusEnd=4)
        .encode(
            x=alt.X(f"{part}:Q", title=None, scale=alt.Scale(domain=[-limit, limit]), axis=alt.Axis(tickCount=5, format="+.1f")),
            y=alt.Y("team:N", sort=list(table.index), title=None, axis=alt.Axis(labelOverlap=False, ticks=False, labelPadding=8)),
            tooltip=[
                alt.Tooltip("team:N", title="Team"),
                alt.Tooltip("attack:Q", title="Attack", format="+.2f"),
                alt.Tooltip("defence:Q", title="Defence", format="+.2f"),
                alt.Tooltip("overall:Q", title="Overall", format="+.2f"),
            ],
        )
    )
    average = alt.Chart(pd.DataFrame({"average": [0]})).mark_rule(color=plots.AXIS).encode(x="average:Q")
    return (average + bars).properties(title=title, height=alt.Step(24))


def show_ratings(model: live.LiveModel, league: str) -> None:
    ratings = model.ratings[league]
    table = model.ratings_table(league)
    away_goals = np.exp(ratings.base)
    st.markdown(
        f"0 is the league average, and a bar to the right is better for both. Teams are in the order of their "
        f"overall rating (attack + defence). An average {league} team scores **{away_goals:.2f}** goals away "
        f"and **{away_goals * np.exp(ratings.home_advantage):.2f}** at home."
    )
    left, right = st.columns(2)
    left.altair_chart(rating_bars(table, "attack", "Attack: scores more than average →"), width="stretch")
    right.altair_chart(rating_bars(table, "defence", "Defence: concedes less than average →"), width="stretch")


def monthly_chart(record: pd.DataFrame) -> alt.Chart:
    """Average log loss per month for the model and the bookmakers."""
    monthly = (
        record.assign(month=record["date"].dt.to_period("M").dt.to_timestamp())
        .groupby("month")
        .agg(Model=("model_log_loss", "mean"), Bookmakers=("bookmaker_log_loss", "mean"), matches=("outcome", "size"))
        .reset_index()
        .melt(["month", "matches"], var_name="who", value_name="log_loss")
    )
    return (
        alt.Chart(monthly, height=320, title="Average log loss by month")
        .mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=80, filled=True, stroke=plots.SURFACE, strokeWidth=2))
        .encode(
            x=alt.X("yearmonth(month):O", title=None, axis=alt.Axis(labelAngle=0, format="%b %Y")),
            y=alt.Y("log_loss:Q", title="Log loss (lower is better)", scale=alt.Scale(zero=False, padding=20)),
            color=alt.Color(
                "who:N",
                title=None,
                scale=alt.Scale(domain=["Model", "Bookmakers"], range=[MODEL_COLOUR, BOOKMAKER_COLOUR]),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("who:N", title=" "),
                alt.Tooltip("yearmonth(month):T", title="Month", format="%B %Y"),
                alt.Tooltip("log_loss:Q", title="Log loss", format=".3f"),
                alt.Tooltip("matches:Q", title="Matches"),
            ],
        )
    )


def show_track_record(model: live.LiveModel, record: pd.DataFrame) -> None:
    st.subheader("This season, replayed")
    st.markdown(
        "Every match played this season in the four leagues, predicted from the matches before it. Log loss "
        "measures how good the probabilities were: lower is better, and saying 33% for everything scores 1.10."
    )
    picked = record[["home", "draw", "away"]].idxmax(axis=1) == record["outcome"]
    tiles = st.columns(4)
    tiles[0].metric("Matches", f"{len(record):,}")
    tiles[1].metric("Model log loss", f"{record['model_log_loss'].mean():.3f}")
    tiles[2].metric("Bookmakers' log loss", f"{record['bookmaker_log_loss'].mean():.3f}")
    tiles[3].metric("Model's favourite won", f"{picked.mean():.0%}")
    st.markdown(
        f"The expected goals missed the real score by **{record['model_goals_miss'].mean():.2f}** goals per team "
        f"on average. The expected goals in the bookmakers' odds missed by **{record['bookmaker_goals_miss'].mean():.2f}**."
    )
    st.altair_chart(monthly_chart(record), width="stretch")

    st.subheader("The prediction log")
    st.markdown(
        "Predictions saved before their result was in my data. **In advance** means saved on an earlier day than "
        "the match. **Late** means the match had already kicked off when it was saved, so those count for less "
        "and are scored on their own."
    )
    log = live.read_log()
    if log.empty:
        st.info("Nothing has been logged yet. Run `python -m football_xg.live` to log the coming fixtures.")
        return
    scored = live.scored_log(model.matches, live.LOG_PATH)
    log["logged"] = np.where(live.logged_in_advance(log), "In advance", "Late")

    summary = []
    for group, in_advance in [("In advance", True), ("Late", False)]:
        played = scored[scored["in_advance"] == in_advance]
        summary.append({
            "Logged": group,
            "Predictions": int((log["logged"] == group).sum()),
            "Played": len(played),
            **{
                name: f"{played[column].mean():.3f}" if len(played) else "no results yet"
                for name, column in [
                    ("Model log loss", "model_log_loss"), ("Bookmakers' log loss", "bookmaker_log_loss"),
                    ("Model goals miss", "model_goals_miss"), ("Bookmakers' goals miss", "bookmaker_goals_miss"),
                ]
            },
        })
    st.dataframe(pd.DataFrame(summary), hide_index=True, width="content")

    results = scored[[*live.MATCH_KEY, "home_goals", "away_goals"]].assign(date=lambda table: pd.to_datetime(table["date"]))
    log = live.add_bookmaker_goals(log.merge(results, on=live.MATCH_KEY, how="left"))
    log = log.sort_values(["date", "time"], ascending=False)
    score = log["home_goals"].map("{:.0f}".format) + "-" + log["away_goals"].map("{:.0f}".format)
    table = pd.concat([
        pd.DataFrame({
            "Logged on": log["logged_on"].dt.strftime("%a %d %b"),
            "Match day": log["date"].dt.strftime("%a %d %b"),
            "Logged": log["logged"],
            "League": log["competition"],
            "Match": log["home_team"] + " v " + log["away_team"],
            "Result": score.where(log["home_goals"].notna(), "no result yet"),
            "Expected goals": goals_pair(log, "home_expected", "away_expected"),
            "Bookmakers: expected goals": goals_pair(log, *live.BOOKMAKER_GOALS),
        }),
        percentages(log, ["home", "draw", "away"], ["Home win", "Draw", "Away win"]),
        percentages(log, live.BOOKMAKER_COLUMNS[:3], ["Bookmakers: home win", "Bookmakers: draw", "Bookmakers: away win"]),
    ], axis=1)
    st.dataframe(table, hide_index=True, column_config=dict.fromkeys(table.columns[8:], PERCENT))


model, fixtures, record = load()

st.title("Football Goals Predictor")
st.caption(
    f"Nikolozi Gagua · C00303433 · results up to {model.matches['date'].max():%d %B %Y} · "
    f"team ratings from goals and shot counts"
)
league = st.radio("League", list(LEAGUE_CODES), horizontal=True)

fixtures_tab, predictor_tab, ratings_tab, record_tab = st.tabs(
    ["Coming fixtures", "Match predictor", "Team ratings", "Track record"]
)
with fixtures_tab:
    show_fixtures(fixtures[fixtures["competition"] == league])
with predictor_tab:
    show_predictor(model, league)
with ratings_tab:
    show_ratings(model, league)
with record_tab:
    show_track_record(model, record)
