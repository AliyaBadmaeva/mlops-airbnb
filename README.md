# MLOps-проект: прогноз цены объявления Inside Airbnb

Курсовой проект ML/DLOps (НИУ ВШЭ, «Аналитика больших данных»).

**Онлайн-демо приложения:** https://mlops-airbnb.streamlit.app

## Задача и данные

- **Задача:** регрессия — предсказать цену за ночь `price` объявления Airbnb в Лондоне по его характеристикам.
- **Данные:** Inside Airbnb London, подготовленный CSV в Yandex Object Storage:
  `s3://mlops26-course-bucket/prepared/listings.csv` (endpoint `https://storage.yandexcloud.net`, регион `ru-central1`).
  Данные читаются напрямую из S3 через `boto3`, скачивать файл вручную не нужно.
  20 151 объявление, 13 колонок, три снимка:

  | Снимок | Объявлений | Роль |
  |---|---|---|
  | 2026-03-21 (март) | 5 997 | train |
  | 2026-06-19 (июнь) | 7 193 | validation |
  | 2026-09-17 (сентябрь) | 6 961 | test |

  Модель видит только мартовский снимок, а проверяется на более поздних. Часть объявлений повторяется между снимками (те же квартиры в другое время), часть — новые.
  - числовые признаки: `latitude`, `longitude`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights`;
  - категориальные: `neighbourhood_cleansed` (районы), `property_type` (тип объекта), `room_type` (тип размещения);
  - служебные, в модель не идут: `listing_id`, `snapshot_date`;
  - цель: `price` — сильно скошена вправо, есть выбросы.
- **Разбиение:** по времени, по колонке `snapshot_date` (самый ранний снимок — train, промежуточный — validation, самый поздний — test). Если снимок в данных один, используется случайное разбиение 80/20 (`SPLIT_MODE=random`).
- **Метрики:** MAE (основная), RMSE, R² на validation и test.
- **Модель:** `sklearn.Pipeline` = приведение типов → `ColumnTransformer` (числовые: медиана + StandardScaler; категориальные: мода + OneHotEncoder) → `HistGradientBoostingRegressor` на `log1p(price)`.

## Структура

```
.
├── notebooks/
│   ├── 01_training.ipynb      # ДЗ1: чтение из S3, split, преобразования, обучение, метрики
│   ├── 02_pipeline.ipynb      # ДЗ1: единый sklearn Pipeline, model.pkl, загрузка и предсказание
│   ├── 03_mlflow.ipynb        # ДЗ2: эксперименты MLflow и сравнение через search_runs()
│   └── 04_statistics.ipynb    # доп. задание: bootstrap-сравнение двух моделей
├── src/
│   ├── config.py              # настройки из переменных окружения
│   ├── data.py                # чтение CSV из S3 (boto3), очистка целевой переменной
│   ├── features.py            # выбор признаков, TypeCaster
│   ├── pipeline.py            # сборка / оценка / сохранение Pipeline, разбиение по снимкам
│   ├── train.py               # batch-обучение (Docker-сервис train)
│   ├── api.py                 # FastAPI: POST /predict (Docker-сервис api)
│   ├── predict_batch.py       # CSV с предсказаниями для Streamlit
│   └── stats.py               # bootstrap и перестановочный тест
├── tests/                     # pytest: данные, Pipeline, save/load, API, статистика
├── predictions/               # baseline.csv (июнь) и new.csv (сентябрь) для Streamlit
├── docker/
│   ├── train.Dockerfile
│   └── api.Dockerfile
├── compose.yaml               # train -> api, общий volume model-data
├── app.py                     # Streamlit-приложение анализа предсказаний
├── .github/workflows/tests.yml
├── requirements.txt           # ядро (Docker, CI)
├── requirements-dev.txt       # + Jupyter, MLflow, Streamlit, pytest
└── .env.example               # шаблон переменных окружения
```

## Настройка S3

Ключи **не хранятся в Git**, в образах и в `compose.yaml`. Они передаются через переменные окружения. Скопируйте шаблон и впишите ключи:

```bash
cp .env.example .env        # Windows PowerShell: Copy-Item .env.example .env
```

| Переменная | Назначение | Значение по умолчанию |
|---|---|---|
| `AWS_ACCESS_KEY_ID` | ID ключа доступа к S3 | — (обязательно) |
| `AWS_SECRET_ACCESS_KEY` | секретный ключ S3 | — (обязательно) |
| `AWS_DEFAULT_REGION` | регион | `ru-central1` |
| `S3_ENDPOINT_URL` | endpoint S3-совместимого хранилища | `https://storage.yandexcloud.net` |
| `S3_BUCKET` | bucket | `mlops26-course-bucket` |
| `S3_KEY` | key объекта | `prepared/listings.csv` |
| `SPLIT_MODE` | `time` — по снимкам, `random` — случайно | `time` |
| `TARGET` | целевая колонка | `price` |
| `DATA_LOCAL_PATH` | необязательно: локальная копия CSV, если S3 недоступен | — |

Файл `.env` подхватывают ноутбуки и скрипты (через `python-dotenv`) и `docker compose` (через `env_file`).

## Локальный запуск

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

jupyter lab                         # ноутбуки из папки notebooks/ — Run All сверху вниз
python -m src.train                 # обучение -> artifacts/model.pkl, metrics.json
```

## Docker: обучение + API

```bash
docker compose up --build
```

1. Сервис `train` читает данные из S3, обучает Pipeline, сохраняет `model.pkl` в volume `model-data` и завершается с кодом 0.
2. Сервис `api` стартует только после успешного `train` (`depends_on: condition: service_completed_successfully`), загружает `model.pkl` из того же volume и слушает порт 8000.

Пример запроса (готовое тело запроса из тестовой выборки сохраняется при обучении и отдаётся по `GET /example`):

```bash
curl http://localhost:8000/example -o request.json
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @request.json
```

Можно передать только часть признаков — недостающие заполнятся импьютерами:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"room_type": "Entire home/apt", "accommodates": 4, "bedrooms": 2}}'
```

Windows PowerShell:

```powershell
Invoke-RestMethod http://localhost:8000/predict -Method Post -ContentType "application/json" `
  -Body '{"features": {"room_type": "Entire home/apt", "accommodates": 4, "bedrooms": 2}}'
```

Ответ на запрос из `/example`:

```json
{"prediction": 251.82, "model_version": "airbnb-price-1", "missing_features": []}
```

Другие эндпоинты: `GET /health`, `GET /model` (список признаков), документация Swagger — http://localhost:8000/docs.

Остановить и удалить volume: `docker compose down -v`.

## MLflow

`notebooks/03_mlflow.ipynb` — 5 запусков: Ridge (2 значения `alpha`), HistGradientBoosting (2 набора параметров), RandomForest. Для каждого логируются гиперпараметры, метрики на validation (июнь) и test (сентябрь), обученный Pipeline (формат MLflow и `model.pkl`). Модели сравниваются по MAE на validation через `mlflow.search_runs()`.

Хранилище локальное: метаданные — `mlflow.db` (SQLite), артефакты — `mlruns/`, оба в Git не попадают. UI по желанию:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Тесты

```bash
pytest
```

Тесты не требуют S3, Docker и полного обучения: синтетическая таблица в формате Inside Airbnb и мок boto3-клиента.

| Файл | Что проверяется |
|---|---|
| `tests/test_data.py` | чтение CSV из S3 (мок), запасной локальный файл, разбор `s3://`, очистка цены, выбор признаков |
| `tests/test_pipeline.py` | структура Pipeline, преобразования без пропусков, число предсказаний, новые категории, save/load, разбиение по снимкам |
| `tests/test_api.py` | `POST /predict` через `fastapi.testclient.TestClient`, частичные и неверные запросы |
| `tests/test_stats.py` | bootstrap-интервалы и тесты значимости |

## CI

`.github/workflows/tests.yml` запускает `pytest` на каждый push и pull request (и вручную): Python 3.11, зависимости из `requirements.txt`. S3-ключи, Docker и MLflow не нужны.

## Streamlit: анализ предсказаний

```bash
streamlit run app.py
```

По умолчанию открываются готовые `predictions/baseline.csv` (прогнозы на июне) и `predictions/new.csv` (на сентябре), поэтому приложение работает без S3. Пересоздать их: `python -m src.train`, затем `python -m src.predict_batch`.

Что показывает: число объектов, статистики и распределение прогнозов, медианный прогноз по типу жилья, качество (если есть истинная цена), сравнение базовой и новой выборок — распределения в одних интервалах, сдвиг медианы, PSI. Фильтр по типу жилья, выгрузка таблицы.

Новую выборку можно загрузить в боковой панели:
- CSV с колонкой прогноза (`prediction`, `pred`, `y_pred`, `predicted_price` или любое имя с `pred` / «прогноз», например `predicted_price_gbp`) и, если есть, истинной ценой (`target`, `price`, `actual`);
- или CSV с сырыми признаками в формате `listings.csv` — тогда прогноз посчитает `artifacts/model.pkl`.

Светлая / тёмная тема — меню ⋮ справа вверху → Settings. Шаблоны CSV — в боковой панели, «Формат CSV».

### Онлайн-версия

Приложение опубликовано в Streamlit Community Cloud: https://mlops-airbnb.streamlit.app. Оно собирается из ветки `main` (Python 3.11, зависимости из `requirements.txt`) и обновляется после каждого merge. Ключи S3 не нужны. Модели `model.pkl` в облаке нет (она не хранится в git), поэтому онлайн можно загружать только CSV с готовыми прогнозами.

## Дополнительное задание: статистика

`notebooks/04_statistics.ipynb`, код — `src/stats.py`.

- **Модели:** A — текущая модель сервиса (HistGradientBoosting), B — кандидат RandomForest, лучший запуск в MLflow.
- **Гипотеза:** H0: MAE_A = MAE_B; H1: MAE_A ≠ MAE_B, α = 0.05.
- **Метод:** обучение на марте; на июне и сентябре — 95% bootstrap-интервалы MAE каждой модели, парный bootstrap разницы MAE_A − MAE_B и перестановочный тест.
- **Решение:** B рекомендуется, только если интервал разницы целиком выше нуля на обеих выборках. Итог — в последней ячейке ноутбука.
