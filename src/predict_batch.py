"""CSV с предсказаниями для Streamlit-приложения (без обращения к API).

1) Любой CSV:  python -m src.predict_batch --input listings.csv --output predictions/my.csv
2) Пара базовая/новая выборка из S3-данных:
               python -m src.predict_batch
   -> predictions/baseline.csv и predictions/new.csv

Если в данных есть снимки (snapshot_date): базовая выборка — validation-снимок
(июнь), новая — test-снимок (сентябрь). Модель обучена на марте, поэтому в
приложении видно, как меняется распределение прогнозов со временем.
Если снимок один — новая выборка имитирует сдвиг: объявления с вместимостью
выше медианы.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src import config
from src.data import prepare_dataset, read_data, to_number
from src.pipeline import has_snapshots, load_pipeline, split_by_snapshot, split_data

OUTPUT_DIR = config.PROJECT_ROOT / "predictions"
KEEP_COLUMNS = ("snapshot_date", "room_type", "neighbourhood_cleansed", "accommodates", "bedrooms", "number_of_reviews")


def predictions_frame(model, X: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
    frame = X[[c for c in KEEP_COLUMNS if c in X.columns]].copy()
    frame["prediction"] = model.predict(X).round(2)
    if y is not None:
        frame["target"] = y.to_numpy()
    return frame


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", help="CSV для предсказания (по умолчанию — тест из S3)")
    parser.add_argument("--output", help="Куда сохранить CSV при --input")
    parser.add_argument("--model-path", default=str(config.MODEL_PATH))
    parser.add_argument("--local-path", default=None, help="Локальная копия данных, если S3 недоступен")
    args = parser.parse_args(argv)

    model = load_pipeline(args.model_path)

    if args.input:
        raw = pd.read_csv(args.input, low_memory=False)
        y = to_number(raw[config.TARGET]) if config.TARGET in raw else None
        X = raw.drop(columns=[config.TARGET], errors="ignore")
        output = Path(args.output or OUTPUT_DIR / "predictions.csv")
        output.parent.mkdir(parents=True, exist_ok=True)
        predictions_frame(model, X, y).to_csv(output, index=False)
        print(f"Сохранено: {output}")
        return

    X, y = prepare_dataset(read_data(local_path=args.local_path), config.TARGET)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if config.SPLIT_MODE == "time" and has_snapshots(X):
        parts = split_by_snapshot(X, y)
        baseline_part = parts["valid"] if len(parts["valid"][0]) else parts["train"]
        pairs = (("baseline", *baseline_part), ("new", *parts["test"]))
    else:
        _, X_test, _, y_test = split_data(X, y)
        shifted = to_number(X_test["accommodates"]) > to_number(X_test["accommodates"]).median() \
            if "accommodates" in X_test else pd.Series(range(len(X_test)), index=X_test.index) % 2 == 1
        pairs = (("baseline", X_test[~shifted], y_test[~shifted]), ("new", X_test[shifted], y_test[shifted]))
    for name, X_part, y_part in pairs:
        frame = predictions_frame(model, X_part, y_part)
        frame.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
        print(f"{name}: {len(frame)} строк -> {OUTPUT_DIR / f'{name}.csv'}")


if __name__ == "__main__":
    main()
