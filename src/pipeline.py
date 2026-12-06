"""Сборка, обучение, оценка и сохранение sklearn Pipeline."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.features import TypeCaster, select_feature_columns

DEFAULT_MODEL = "hgb"
DEFAULT_PARAMS = {
    "hgb": {"learning_rate": 0.05, "max_iter": 300, "max_depth": None, "min_samples_leaf": 20},
    "rf": {"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 2},
    "ridge": {"alpha": 1.0},
}


def has_snapshots(X: pd.DataFrame, column: str = config.SNAPSHOT_COLUMN) -> bool:
    return column in X.columns and X[column].nunique(dropna=True) >= 2


def split_by_snapshot(X: pd.DataFrame, y: pd.Series,
                      column: str = config.SNAPSHOT_COLUMN) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Разбиение по времени: самый ранний снимок — train, самый поздний — test,
    промежуточные — valid (если снимков два, valid пустой)."""
    dates = sorted(X[column].dropna().unique())
    if len(dates) < 2:
        raise ValueError(f"Для разбиения по времени нужно минимум 2 значения {column!r}")
    is_train = X[column] == dates[0]
    is_test = X[column] == dates[-1]
    is_valid = ~(is_train | is_test)
    return {name: (X[mask], y[mask]) for name, mask in
            (("train", is_train), ("valid", is_valid), ("test", is_test))}


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = config.TEST_SIZE,
               random_state: int = config.RANDOM_STATE):
    """train/test: по снимкам (март -> сентябрь), если они есть, иначе случайно."""
    if config.SPLIT_MODE == "time" and has_snapshots(X):
        parts = split_by_snapshot(X, y)
        (X_train, y_train), (X_test, y_test) = parts["train"], parts["test"]
        return X_train, X_test, y_train, y_test
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def validation_part(X: pd.DataFrame, y: pd.Series):
    """Валидационный снимок (июнь) или None, если разбиение не по времени."""
    if config.SPLIT_MODE == "time" and has_snapshots(X):
        X_valid, y_valid = split_by_snapshot(X, y)["valid"]
        if len(X_valid):
            return X_valid, y_valid
    return None


def make_regressor(model_name: str = DEFAULT_MODEL, params: dict | None = None,
                   random_state: int = config.RANDOM_STATE):
    params = {**DEFAULT_PARAMS[model_name], **(params or {})}
    if model_name == "hgb":
        return HistGradientBoostingRegressor(random_state=random_state, **params)
    if model_name == "rf":
        return RandomForestRegressor(random_state=random_state, n_jobs=-1, **params)
    if model_name == "ridge":
        return Ridge(**params)
    raise ValueError(f"Неизвестная модель: {model_name}. Доступны: {list(DEFAULT_PARAMS)}")


def build_pipeline(numeric_columns: list[str], categorical_columns: list[str],
                   model_name: str = DEFAULT_MODEL, params: dict | None = None) -> Pipeline:
    """Предобработка + модель в одном Pipeline.

    ColumnTransformer нужен, потому что признаки разных типов:
    числовые — медиана + масштабирование, категориальные — мода + one-hot.
    Цена сильно скошена вправо, поэтому модель учится на log1p(price),
    а предсказание автоматически возвращается в рубли/доллары через expm1.
    """
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    category_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                                 sparse_output=False)),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric_pipe, numeric_columns),
        ("category", category_pipe, categorical_columns),
    ], remainder="drop")
    model = TransformedTargetRegressor(
        regressor=make_regressor(model_name, params), func=np.log1p, inverse_func=np.expm1)
    return Pipeline([
        ("types", TypeCaster(numeric_columns, categorical_columns)),
        ("preprocess", preprocess),
        ("model", model),
    ])


def fit_pipeline(X_train: pd.DataFrame, y_train: pd.Series, model_name: str = DEFAULT_MODEL,
                 params: dict | None = None) -> Pipeline:
    """Выбор колонок и fit — только на train."""
    numeric, categorical = select_feature_columns(X_train)
    pipeline = build_pipeline(numeric, categorical, model_name, params)
    pipeline.fit(X_train[numeric + categorical], y_train)
    return pipeline


def evaluate(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    predictions = pipeline.predict(X_test)
    return {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "mae_log": float(mean_absolute_error(np.log1p(y_test), np.log1p(np.clip(predictions, 0, None)))),
        "test_rows": int(len(y_test)),
    }


def feature_columns(pipeline: Pipeline) -> list[str]:
    caster = pipeline.named_steps["types"]
    return list(caster.numeric_columns) + list(caster.categorical_columns)


def save_pipeline(pipeline: Pipeline, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(pipeline, file)
    return path


def load_pipeline(path: str | Path) -> Pipeline:
    with Path(path).open("rb") as file:
        return pickle.load(file)
