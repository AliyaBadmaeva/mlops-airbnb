"""Настройки проекта. Всё, что зависит от окружения, читается из переменных окружения.

Ключи S3 в код не пишем: boto3 сам берёт AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY
из окружения (или из файла .env, если установлен python-dotenv).
"""

import os
from pathlib import Path

try:  # .env удобно использовать локально; в Docker переменные приходят через env_file
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - dotenv необязателен
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent

S3_ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
S3_REGION = os.getenv("AWS_DEFAULT_REGION", "ru-central1")
S3_BUCKET = os.getenv("S3_BUCKET", "mlops26-course-bucket")
S3_KEY = os.getenv("S3_KEY", "prepared/listings.csv")

# Локальная копия CSV: используется, только если S3 недоступен (необязательно).
DATA_LOCAL_PATH = os.getenv("DATA_LOCAL_PATH") or None

TARGET = os.getenv("TARGET", "price")
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))

# Разбиение по времени (как в курсе): самый ранний снимок — train, самый поздний — test,
# промежуточные — validation. SPLIT_MODE=random — случайное разбиение (если снимок один).
SNAPSHOT_COLUMN = os.getenv("SNAPSHOT_COLUMN", "snapshot_date")
SPLIT_MODE = os.getenv("SPLIT_MODE", "time")

ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", str(PROJECT_ROOT / "artifacts")))
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(ARTIFACTS_DIR / "model.pkl")))
MODEL_VERSION = os.getenv("MODEL_VERSION", "airbnb-price-1")
