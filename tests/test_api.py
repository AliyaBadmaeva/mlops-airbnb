import json

import pytest
from fastapi.testclient import TestClient

from src import config
from src.data import to_json_value
from src.pipeline import feature_columns, save_pipeline


@pytest.fixture
def client(fitted_pipeline, small_split, tmp_path, monkeypatch):
    model_path = save_pipeline(fitted_pipeline, tmp_path / "model.pkl")
    _, X_test, _, _ = small_split
    example = {name: X_test.iloc[0][name] for name in feature_columns(fitted_pipeline)}
    example = {k: to_json_value(v) for k, v in example.items()}
    (tmp_path / "example_request.json").write_text(json.dumps({"features": example}))
    monkeypatch.setattr(config, "MODEL_PATH", model_path)

    from src.api import app
    with TestClient(app) as test_client:   # with запускает lifespan -> загрузка модели
        yield test_client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_number(client):
    payload = client.get("/example").json()
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] > 0
    assert body["missing_features"] == []


def test_predict_with_partial_features(client):
    response = client.post("/predict", json={"features": {"room_type": "Private room", "accommodates": 2}})
    assert response.status_code == 200
    assert "bedrooms" in response.json()["missing_features"]


def test_predict_rejects_unknown_feature(client):
    response = client.post("/predict", json={"features": {"spaceship": 1}})
    assert response.status_code == 422


def test_predict_rejects_empty_body(client):
    assert client.post("/predict", json={"features": {}}).status_code == 422
