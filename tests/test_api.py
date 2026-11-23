"""API tests use a tiny in-memory model, never raw data or MLflow."""

import math

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from app.main import app, get_model


@pytest.fixture
def payload():
    return {
        "rooms": 3, "members": 4, "ac_hours_per_day": 5.0,
        "avg_temp_c": 32.0, "house_area_sqft": 900.0, "solar_kw": 1.0,
        "connection": "domestic", "feeder": "Feeder-1",
    }


@pytest.fixture
def client(payload):
    numeric = [key for key in payload if key not in ("connection", "feeder")]
    preprocessing = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), ["connection", "feeder"]),
    ])
    model = Pipeline([("preprocessing", preprocessing), ("regressor", DummyRegressor())])
    model.fit(pd.DataFrame([payload, {**payload, "rooms": 4}]), [200.0, 300.0])
    app.dependency_overrides[get_model] = lambda: model
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_valid_prediction(client, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    prediction = response.json()["prediction"]
    assert isinstance(prediction, (int, float))
    assert math.isfinite(prediction)


@pytest.mark.parametrize("field,value", [("avg_temp_c", 66), ("solar_kw", -1)])
def test_invalid_limits(client, payload, field, value):
    payload[field] = value
    assert client.post("/predict", json=payload).status_code == 422


def test_boundary_values(client, payload):
    payload.update(avg_temp_c=65, solar_kw=0)
    assert client.post("/predict", json=payload).status_code == 200


def test_extra_field_rejected(client, payload):
    payload["record_id"] = "unexpected"
    assert client.post("/predict", json=payload).status_code == 422


@pytest.mark.parametrize("field", [
    "rooms", "members", "ac_hours_per_day", "avg_temp_c",
    "house_area_sqft", "solar_kw", "connection", "feeder",
])
def test_each_field_required(client, payload, field):
    del payload[field]
    assert client.post("/predict", json=payload).status_code == 422
