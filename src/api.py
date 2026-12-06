"""FastAPI-сервис: загружает готовый model.pkl из volume при старте, без обучения.

Запуск локально: uvicorn src.api:app --port 8000
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src import config
from src.pipeline import feature_columns, load_pipeline

FeatureValue = float | int | str | bool | None


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(config.MODEL_PATH)
    if not model_path.exists():
        raise RuntimeError(f"Нет модели {model_path}. Сначала запустите обучение (сервис train).")
    app.state.model = load_pipeline(model_path)
    app.state.features = feature_columns(app.state.model)
    print(f"Модель загружена: {model_path}, признаков: {len(app.state.features)}")
    yield


app = FastAPI(title="Inside Airbnb price API", version=config.MODEL_VERSION, lifespan=lifespan)


class PredictRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"features": {
        "room_type": "Entire home/apt", "accommodates": 4, "bedrooms": 2,
        "neighbourhood_cleansed": "Tverskoy", "number_of_reviews": 12}}})
    features: dict[str, FeatureValue] = Field(
        min_length=1, description="Признаки объявления. Отсутствующие будут заполнены как пропуски.")


class PredictResponse(BaseModel):
    prediction: float
    model_version: str
    missing_features: list[str]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": hasattr(app.state, "model")}


@app.get("/model")
def model_info():
    return {"version": config.MODEL_VERSION, "target": config.TARGET, "features": app.state.features}


@app.get("/example")
def example():
    """Готовое тело запроса для /predict (сохраняется при обучении)."""
    path = Path(config.MODEL_PATH).with_name("example_request.json")
    if not path.exists():
        raise HTTPException(status_code=404, detail="example_request.json не найден")
    return json.loads(path.read_text())


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    known = set(app.state.features)
    unknown = sorted(set(request.features) - known)
    if unknown:
        raise HTTPException(status_code=422, detail={"unknown_features": unknown,
                                                     "hint": "Список признаков: GET /model"})
    row = pd.DataFrame([{name: request.features.get(name) for name in app.state.features}])
    prediction = float(app.state.model.predict(row)[0])
    missing = [name for name in app.state.features if name not in request.features]
    return {"prediction": round(prediction, 2), "model_version": config.MODEL_VERSION,
            "missing_features": missing}
