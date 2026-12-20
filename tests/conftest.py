"""Общие фикстуры: маленькая синтетическая таблица в формате Inside Airbnb.

Тесты не ходят в S3, не обучают модель на полных данных и не требуют Docker.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

NEIGHBOURHOODS = ["Tverskoy", "Arbat", "Presnensky", "Basmanny", "Khamovniki"]
ROOM_TYPES = ["Entire home/apt", "Private room", "Shared room"]


def make_listings(n: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    room = rng.choice(ROOM_TYPES, size=n, p=[0.6, 0.35, 0.05])
    accommodates = rng.integers(1, 8, size=n)
    bedrooms = np.maximum(1, accommodates // 2)
    base = np.where(room == "Entire home/apt", 80, np.where(room == "Private room", 40, 20))
    price = base + accommodates * 15 + rng.normal(0, 10, size=n)
    price = np.clip(price, 10, None)
    df = pd.DataFrame({
        "id": np.arange(n) + 1000,
        "listing_url": [f"https://airbnb.com/rooms/{i}" for i in range(n)],
        "name": [f"Cozy flat #{i}" for i in range(n)],
        "host_response_rate": [f"{v}%" for v in rng.integers(50, 101, size=n)],
        "host_is_superhost": rng.choice(["t", "f"], size=n),
        "neighbourhood_cleansed": rng.choice(NEIGHBOURHOODS, size=n),
        "latitude": 55.75 + rng.normal(0, 0.02, size=n),
        "longitude": 37.62 + rng.normal(0, 0.02, size=n),
        "room_type": room,
        "accommodates": accommodates,
        "bedrooms": bedrooms.astype(float),
        "number_of_reviews": rng.integers(0, 200, size=n),
        "review_scores_rating": np.round(rng.uniform(3.5, 5, size=n), 2),
        "last_review": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "estimated_revenue_l365d": price * 100,
        "price": [f"${p:,.2f}" for p in price],
    })
    df.loc[df.sample(frac=0.1, random_state=seed).index, "bedrooms"] = np.nan
    df.loc[df.sample(frac=0.05, random_state=seed + 1).index, "neighbourhood_cleansed"] = np.nan
    return df


@pytest.fixture
def listings() -> pd.DataFrame:
    return make_listings()


@pytest.fixture
def small_split(listings):
    from src.data import prepare_dataset
    from src.pipeline import split_data

    X, y = prepare_dataset(listings, "price")
    return split_data(X, y, test_size=0.25, random_state=0)


@pytest.fixture
def fitted_pipeline(small_split):
    from src.pipeline import fit_pipeline

    X_train, _, y_train, _ = small_split
    # Маленькая быстрая модель: тестам нужна корректность, а не качество.
    return fit_pipeline(X_train, y_train, model_name="ridge")
