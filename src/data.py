"""Чтение данных из S3 и общая подготовка таблицы (без обучаемых шагов)."""

from __future__ import annotations

import re
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from src import config

_MONEY_RE = re.compile(r"[$,\s]")


def parse_s3_uri(uri: str) -> tuple[str, str]:
    """s3://bucket/path/to/file.csv -> ("bucket", "path/to/file.csv")."""
    if not uri.startswith("s3://"):
        raise ValueError(f"Ожидался адрес вида s3://bucket/key, получено: {uri}")
    bucket, _, key = uri[len("s3://"):].partition("/")
    if not bucket or not key:
        raise ValueError(f"В адресе нет bucket или key: {uri}")
    return bucket, key


def make_s3_client():
    """Клиент для S3-совместимого хранилища. Ключи берутся из окружения."""
    return boto3.client(
        "s3",
        endpoint_url=config.S3_ENDPOINT_URL or None,
        region_name=config.S3_REGION,
        config=Config(connect_timeout=10, read_timeout=60, retries={"max_attempts": 3}),
    )


def read_s3_csv(bucket: str, key: str, client=None) -> pd.DataFrame:
    """Прочитать CSV из S3 по bucket и key через boto3 (без скачивания на диск)."""
    client = client or make_s3_client()
    response = client.get_object(Bucket=bucket, Key=key)
    with response["Body"] as body:
        return pd.read_csv(body, low_memory=False)


def read_data(bucket: str | None = None, key: str | None = None,
              local_path: str | Path | None = None, client=None) -> pd.DataFrame:
    """Сначала S3; при сбое доступа или сети — локальная копия, если она указана."""
    bucket = bucket or config.S3_BUCKET
    key = key or config.S3_KEY
    local_path = local_path or config.DATA_LOCAL_PATH
    try:
        df = read_s3_csv(bucket, key, client=client)
        print(f"Данные прочитаны из s3://{bucket}/{key}: {df.shape}")
        return df
    except (BotoCoreError, ClientError, OSError) as error:
        if not local_path:
            raise
        print(f"S3 недоступен ({type(error).__name__}: {error}). Читаю локальный файл {local_path}")
        return pd.read_csv(local_path, low_memory=False)


def to_number(series: pd.Series) -> pd.Series:
    """'$1,200.00' -> 1200.0, '95%' -> 95.0, 't'/'f' не трогаем (станут NaN)."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    cleaned = series.astype("string").str.replace(_MONEY_RE, "", regex=True).str.rstrip("%")
    return pd.to_numeric(cleaned, errors="coerce").astype(float)


def to_json_value(value):
    """numpy/pandas-значение -> обычный Python для JSON (NaN -> None)."""
    if value is None or value is pd.NA:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def prepare_dataset(df: pd.DataFrame, target: str = config.TARGET) -> tuple[pd.DataFrame, pd.Series]:
    """Отделить целевую переменную и убрать строки, где она пустая или неположительная.

    Здесь только построчная очистка без статистик по выборке, поэтому её можно
    делать до train/test split: утечки нет.
    """
    if target not in df.columns:
        raise KeyError(f"В данных нет колонки {target!r}. Колонки: {list(df.columns)[:30]}. "
                       "Укажите нужную через переменную окружения TARGET.")
    y = to_number(df[target])
    mask = y.notna() & np.isfinite(y) & (y > 0)
    X = df.loc[mask].drop(columns=[target]).reset_index(drop=True)
    y = y.loc[mask].reset_index(drop=True)
    return X, y
