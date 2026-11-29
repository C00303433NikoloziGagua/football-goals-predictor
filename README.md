# Football Goals Predictor

**Nikolozi Gagua** · C00303433
[LinkedIn](https://www.linkedin.com/in/nikolozi-gagua-0a3989322) · [GitHub](https://github.com/C00303433NikoloziGagua)

My Data Science & Machine Learning portfolio project. It predicts goals in football matches using
expected goals (xG), which is the chance that a shot becomes a goal.

**Status:** all three parts are done: the shot-level xG model, the team ratings and match predictions, and
the live predictions with an API, a dashboard and a prediction log.

## Part 1: xG model

[`notebooks/01_xg_model.ipynb`](notebooks/01_xg_model.ipynb) covers the full process: data selection,
cleaning, feature engineering, a time-based train/test split, three models (distance-only baseline,
logistic regression, LightGBM), validation against StatsBomb's own xG, and a conclusion.

## Part 2: match model

[`notebooks/02_match_model.ipynb`](notebooks/02_match_model.ipynb) turns the xG into an attack and a defence
rating for every team (a Poisson model with the Dixon-Coles adjustment) and predicts each match from the ones
played before it. It compares ratings built from goals, from xG and from a mix of the two, and scores them
against bookmaker odds from Football-Data.co.uk.

Log loss on the 443 matches from March to May 2016 (lower is better):

| Probabilities | Log loss |
|---|---|
| Base rates | 1.058 |
| Ratings from goals | 0.985 |
| Ratings from xG | 0.977 |
| Ratings from 75% xG and 25% goals | 0.976 |
| Bookmakers | 0.951 |

## Part 3: live predictions

[`notebooks/03_live_predictions.ipynb`](notebooks/03_live_predictions.ipynb) moves the match model to the season
being played now. StatsBomb has no shot data for current seasons, so the live ratings are built from what
Football-Data.co.uk publishes every week: results and shot counts. The notebook works out what a shot is worth
in xG on 2015/16, chooses the settings on 2022/23 and 2023/24, and tests them on 2024/25 and 2025/26.

Log loss on the 2,892 matches of the two test seasons (lower is better):

| Probabilities | Log loss |
|---|---|
| Base rates | 1.074 |
| Ratings from goals | 0.994 |
| Ratings from shot counts | 0.996 |
| Ratings from half goals and half shot counts | 0.989 |
| Bookmakers | 0.971 |

Bookmakers don't publish expected goals, so the notebook also works out the ones their odds imply and compares
them with mine. Per team per match, theirs miss the real score by 0.87 goals and mine by 0.89, against 0.95 for
giving every team the league average.

The live model is then used in three places, all running on `football_xg/live.py`:

- **API** (FastAPI): teams, ratings, the coming fixtures, a prediction for any two teams and the track record.
- **Dashboard** (Streamlit): the same four things as tabs, with the bookmakers' probabilities and the expected
  goals in their odds next to mine.
- **Prediction log** (`predictions/log.csv`): a GitHub Actions job logs the coming fixtures every morning,
  before they kick off, and they get scored against the bookmakers once the results are in.
  The log started in the middle of a round, so its first 36 entries were logged late: after kick-off, but
  before Football-Data.co.uk had published the results. Their `logged_on` date shows that, and they're scored
  apart from the ones logged in advance.

## Project layout

```
football_xg/            Python package used by the notebooks, the API and the dashboard
    data.py             downloads StatsBomb open data and builds the shots / matches / players Parquet files
    features.py         distance, angle and freeze-frame features
    models.py           model pipelines and time-ordered hyperparameter tuning
    results.py          downloads Football-Data.co.uk results, shot counts and odds for any season
    team_xg.py          xG for every shot of the season and the one-row-per-match table (DuckDB)
    match_model.py      team ratings, Dixon-Coles score probabilities, match-day-by-match-day prediction and
                        the expected goals that a set of odds implies
    live.py             the live model: this season's ratings, the coming fixtures and the prediction log
    api.py              the FastAPI app
    evaluation.py       metrics and bootstraps for comparing models
    plots.py            chart style, pitch maps, calibration plot and score grid
notebooks/
    01_xg_model.ipynb           Part 1: the shot-level xG model
    02_match_model.ipynb        Part 2: team ratings and match predictions
    03_live_predictions.ipynb   Part 3: shot counts instead of xG, a five-season test and the live model
dashboard.py            the Streamlit dashboard
predictions/log.csv     every prediction, logged before its result was known
tests/                  pytest tests on a small made-up league
.github/workflows/      the scheduled job that refreshes the prediction log
data/                   created on the first run, not committed
diary.md                weekly project log
```

## Running it

Needs Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m football_xg.data
python -m football_xg.results
python -m football_xg.team_xg
jupyter notebook notebooks
```

`python -m football_xg.data` downloads about 1,500 matches of event data (around 5GB of transfer)
the first time. Only the shots and each player's pass counts per foot get kept on disk, and later runs read from the cache.
`python -m football_xg.results` downloads four small CSV files from Football-Data.co.uk, and
`python -m football_xg.team_xg` gives every shot its xG and builds the table of matches that notebook 02 uses.

The live part only needs Football-Data.co.uk, so it works without the StatsBomb download:

```bash
python -m football_xg.live                 # download the latest results and log the coming fixtures
python -m football_xg.live --late          # the same, plus fixtures that kicked off but have no result in the data yet
python -m uvicorn football_xg.api:app      # the API, with a page to try it at http://127.0.0.1:8000/docs
python -m streamlit run dashboard.py       # the dashboard
python -m pytest                           # the tests
```

Notebook 03 downloads five more seasons the first time (20 small files), and its settings search takes a few minutes.

## Technology choices

| Area | Choice | Why |
|---|---|---|
| Language | Python 3.12 | best library support for data work and ML |
| Data | StatsBomb Open Data | free event data with shot locations and freeze frames, which an xG model needs |
| Storage | Parquet + DuckDB | Parquet is compact and typed, and DuckDB can run SQL straight on the files without a server |
| Models | scikit-learn, LightGBM | logistic regression is easy to explain; LightGBM handles non-linear effects and missing values |
| Validation | time-based split, `TimeSeriesSplit` | the model is never tested on shots from before the ones it was trained on |
| Results and odds | Football-Data.co.uk | free results and bookmaker odds for the same matches, used as the benchmark |
| Match model | Poisson ratings with the Dixon-Coles adjustment, fitted with SciPy | the standard model for low-scoring football, and every rating is easy to read |
| Match validation | predicting one match day at a time | the ratings only ever use matches that had already been played |
| Live data | Football-Data.co.uk results and shot counts | updated twice a week for the current season, which StatsBomb's open data isn't |
| API | FastAPI | checks the inputs from type hints and builds the `/docs` page by itself |
| Dashboard | Streamlit, with Altair charts | a whole dashboard in one Python file, and it can import the model directly |
| Prediction log | a CSV file committed by GitHub Actions | no database or passwords to look after, and the git history shows when each prediction was made |
| Tests | pytest | checks the model and the log on a made-up league, without downloading anything |
| Notebooks | Jupyter | shows the code, results and reasoning together |

## Data

StatsBomb Open Data, used under its non-commercial licence: https://github.com/statsbomb/open-data

Results and bookmaker odds from Football-Data.co.uk: https://www.football-data.co.uk/data.php
