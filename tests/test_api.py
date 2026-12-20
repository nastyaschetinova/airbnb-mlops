import numpy as np
import pytest
from fastapi.testclient import TestClient
from src import app as app_module


VALID_LISTING = {
    "latitude": 51.5141,
    "longitude": -0.1768,
    "accommodates": 4,
    "bathrooms": 1.0,
    "bedrooms": 2.0,
    "beds": 2.0,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt",
}


@pytest.fixture
def client(model_file, monkeypatch):
    monkeypatch.setattr(app_module, "MODEL_PATH", model_file)
    with TestClient(app_module.app) as test_client:
        yield test_client


def test_predict(client):
    response = client.post("/predict", json=VALID_LISTING)

    assert response.status_code == 200
    body = response.json()
    assert type(body["price"]) is float
    assert body["price"] > 0
    assert body["currency"] == "GBP"



@pytest.mark.parametrize("change", [
    {"accommodates": 0},
    {"latitude": "not a number"},
    {"unexpected_field": 1},
])
def test_predict_bad_request(client, change):
    response = client.post("/predict", json={**VALID_LISTING, **change})
    assert response.status_code == 422


def test_predict_empty_body(client):
    response = client.post("/predict", json={})
    assert response.status_code == 422



class ModelStub:
    def predict(self, X):
        return np.array([123.456])


def test_predict_with_stub(client, monkeypatch):
    monkeypatch.setattr(app_module.app.state, "model", ModelStub())

    response = client.post("/predict", json=VALID_LISTING)

    assert response.json() == {"price": 123.46, "currency": "GBP"}