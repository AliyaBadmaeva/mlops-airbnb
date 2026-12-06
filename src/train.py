"""Batch-обучение: S3 -> подготовка -> Pipeline -> метрики -> model.pkl.

Запуск локально:   python -m src.train
Запуск в Docker:   docker compose run --rm train
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src import config
from src.data import prepare_dataset, read_data, to_json_value
from src.pipeline import (DEFAULT_MODEL, DEFAULT_PARAMS, evaluate, feature_columns, fit_pipeline,
                          save_pipeline, split_data, validation_part)


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Обучить Pipeline на данных из S3 и сохранить model.pkl")
    parser.add_argument("--output-dir", default=str(config.ARTIFACTS_DIR))
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=list(DEFAULT_PARAMS))
    parser.add_argument("--local-path", default=None, help="Локальный CSV, если S3 недоступен")
    args = parser.parse_args(argv)

    raw = read_data(local_path=args.local_path)
    X, y = prepare_dataset(raw, config.TARGET)
    X_train, X_test, y_train, y_test = split_data(X, y)

    pipeline = fit_pipeline(X_train, y_train, model_name=args.model)
    metrics = evaluate(pipeline, X_test, y_test)
    valid = validation_part(X, y)
    if valid is not None:
        valid_metrics = evaluate(pipeline, *valid)
        valid_metrics["rows"] = valid_metrics.pop("test_rows")
        metrics.update({f"valid_{name}": value for name, value in valid_metrics.items()})
    metrics.update({"train_rows": int(len(X_train)), "model": args.model,
                    "features": len(feature_columns(pipeline))})

    output_dir = Path(args.output_dir)
    model_path = save_pipeline(pipeline, output_dir / "model.pkl")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")

    # Пример запроса к API: первая строка теста с теми признаками, которые ждёт модель.
    example = {column: to_json_value(X_test.iloc[0][column]) for column in feature_columns(pipeline)}
    (output_dir / "example_request.json").write_text(
        json.dumps({"features": example}, indent=2, ensure_ascii=False) + "\n")

    print(json.dumps(metrics, ensure_ascii=False))
    print(f"Модель сохранена: {model_path}")
    return metrics


if __name__ == "__main__":
    main()
