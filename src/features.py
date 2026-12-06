"""Выбор признаков и преобразование типов внутри sklearn Pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.data import to_number

MAX_MISSING_SHARE = 0.6     # колонки, где пропусков больше, не используем
MAX_CATEGORIES = 300        # строковые колонки с большим числом значений — это свободный текст/даты
NUMERIC_SHARE = 0.9         # строковая колонка числовая, если 90% значений парсятся как число
MAX_UNIQUE_SHARE = 0.5     # если почти все значения разные — это не категория
LEAK_MARKERS = ("revenue",)  # признаки, посчитанные из цены (утечка целевой переменной)


def _is_service_column(name: str) -> bool:
    lowered = name.lower()
    return (lowered == "id" or lowered.endswith("_id") or "url" in lowered
            or any(marker in lowered for marker in LEAK_MARKERS))


def _looks_like_dates(values: pd.Series) -> bool:
    sample = values.astype(str).head(200)
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return parsed.notna().mean() >= NUMERIC_SHARE


def select_feature_columns(X: pd.DataFrame, target: str | None = None) -> tuple[list[str], list[str]]:
    """Разделить колонки на числовые и категориальные. Вызывать только на train.

    Возвращает (numeric, categorical). Остальные колонки (id, url, длинный текст,
    даты, почти пустые) в модель не идут.
    """
    numeric, categorical = [], []
    for column in X.columns:
        if _is_service_column(column) or (target and target.lower() in column.lower()):
            continue
        values = X[column]
        if values.isna().mean() > MAX_MISSING_SHARE:
            continue
        if pd.api.types.is_bool_dtype(values):
            categorical.append(column)
            continue
        if pd.api.types.is_numeric_dtype(values):
            if values.nunique(dropna=True) > 1:
                numeric.append(column)
            continue
        non_null = values.dropna()
        if non_null.empty:
            continue
        if to_number(non_null).notna().mean() >= NUMERIC_SHARE:
            numeric.append(column)
            continue
        unique = non_null.nunique()
        if unique <= 1 or unique > MAX_CATEGORIES or unique / len(non_null) > MAX_UNIQUE_SHARE:
            continue  # константа, свободный текст или почти уникальные значения
        if _looks_like_dates(non_null):
            continue
        categorical.append(column)
    return numeric, categorical


class TypeCaster(BaseEstimator, TransformerMixin):
    """Приводит типы: '$1,200' -> 1200.0, '95%' -> 95.0, категории -> str.

    Не обучается на данных (fit ничего не запоминает, кроме списков колонок),
    поэтому одинаково работает на train, test и в API. Отсутствующие в запросе
    колонки добавляются как пропуски — их заполнит SimpleImputer.
    """

    def __init__(self, numeric_columns=None, categorical_columns=None):
        self.numeric_columns = numeric_columns
        self.categorical_columns = categorical_columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        result = pd.DataFrame(index=X.index)
        for column in self.numeric_columns or []:
            result[column] = to_number(X[column]) if column in X else np.nan
        for column in self.categorical_columns or []:
            if column in X:
                values = X[column]
                result[column] = values.where(values.isna(), values.astype(str)).astype(object)
            else:
                result[column] = np.nan
            result[column] = result[column].where(result[column].notna(), np.nan).astype(object)
        return result

    def get_feature_names_out(self, input_features=None):
        return np.array(list(self.numeric_columns or []) + list(self.categorical_columns or []), dtype=object)
