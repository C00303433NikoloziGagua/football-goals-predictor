"""
Nikolozi Gagua - C00303433

Model pipelines and tuning for the xG model.
"""
from __future__ import annotations

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from football_xg.features import BOOLEAN_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES

RANDOM_STATE = 42


def make_preprocessor(linear: bool) -> ColumnTransformer:
    """Shared preprocessing. Linear models need imputing and scaling, LightGBM copes with NaNs itself."""
    if linear:
        numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    else:
        numeric = "passthrough"

    # rare categories (overhead kicks, kick-off shots...) get lumped together instead of getting their own column
    categorical = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30, sparse_output=False)

    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
        ("boolean", "passthrough", BOOLEAN_FEATURES),
    ])


def distance_baseline() -> Pipeline:
    """Logistic regression on distance only - the simplest xG model, everything else has to beat it."""
    return Pipeline([
        ("select", ColumnTransformer([("distance", "passthrough", ["distance"])])),
        ("model", LogisticRegression()),
    ])


def logistic_xg() -> Pipeline:
    return Pipeline([
        ("prep", make_preprocessor(linear=True)),
        ("model", LogisticRegression(max_iter=2000)),
    ])


def lightgbm_xg() -> Pipeline:
    model = LGBMClassifier(
        objective="binary",
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=-1,
    )
    return Pipeline([("prep", make_preprocessor(linear=False)), ("model", model)])


def tune(
    pipeline: Pipeline,
    param_grid: dict,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
) -> GridSearchCV:
    """Grid search scored on log loss.

    X has to be sorted by kick-off time. TimeSeriesSplit then always validates on shots
    that happened after the ones the model was trained on.
    """
    search = GridSearchCV(
        pipeline,
        param_grid,
        scoring="neg_log_loss",
        cv=TimeSeriesSplit(n_splits=n_splits),
        n_jobs=-1,
    )
    search.fit(X, y)
    return search
