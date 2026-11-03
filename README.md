# Football Goals Predictor

**Nikolozi Gagua** · C00303433
[LinkedIn](https://www.linkedin.com/in/nikolozi-gagua-0a3989322) · [GitHub](https://github.com/C00303433NikoloziGagua)

My Data Science & Machine Learning portfolio project. It predicts goals in football matches using
expected goals (xG), which is the chance that a shot becomes a goal.

**Status:** draft. Part 1, the shot-level xG model, is done. Team ratings and match predictions come next.

## Part 1: xG model

[`notebooks/01_xg_model.ipynb`](notebooks/01_xg_model.ipynb) covers the full process: data selection,
cleaning, feature engineering, a time-based train/test split, three models (distance-only baseline,
logistic regression, LightGBM), validation against StatsBomb's own xG, and a conclusion.

## Project layout

```
football_xg/            Python package used by the notebooks
    data.py             downloads StatsBomb open data and builds the shots / matches / players Parquet files
    features.py         distance, angle and freeze-frame features
    models.py           model pipelines and time-ordered hyperparameter tuning
    evaluation.py       metrics and a match-level bootstrap for comparing models
    plots.py            chart style, pitch maps and calibration plot
notebooks/
    01_xg_model.ipynb   Part 1 of the portfolio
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
jupyter notebook notebooks/01_xg_model.ipynb
```

`python -m football_xg.data` downloads about 1,500 matches of event data (around 5GB of transfer)
the first time. Only the shots and each player's pass counts per foot get kept on disk, and later runs read from the cache.

## Technology choices

| Area | Choice | Why |
|---|---|---|
| Language | Python 3.12 | best library support for data work and ML |
| Data | StatsBomb Open Data | free event data with shot locations and freeze frames, which an xG model needs |
| Storage | Parquet + DuckDB | Parquet is compact and typed, and DuckDB can run SQL straight on the files without a server |
| Models | scikit-learn, LightGBM | logistic regression is easy to explain; LightGBM handles non-linear effects and missing values |
| Validation | time-based split, `TimeSeriesSplit` | the model is never tested on shots from before the ones it was trained on |
| Notebooks | Jupyter | shows the code, results and reasoning together |

## Data

StatsBomb Open Data, used under its non-commercial licence: https://github.com/statsbomb/open-data
