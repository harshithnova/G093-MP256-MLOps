"""Prediction service: python -m uvicorn app.main:app --host 0.0.0.0 --port 8000."""

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import Depends, FastAPI
from pydantic import BaseModel, ConfigDict, Field


app = FastAPI(title="MP256 Household Electricity Prediction")
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    rooms: int
    members: int
    ac_hours_per_day: float
    avg_temp_c: float = Field(..., le=65)
    house_area_sqft: float
    solar_kw: float = Field(..., ge=0)
    connection: str
    feeder: str


@lru_cache(maxsize=1)
def get_model():
    """Load once on the first prediction; tests can substitute a fixture."""
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest, model=Depends(get_model)):
    row = pd.DataFrame([request.model_dump()])
    return {"prediction": float(model.predict(row)[0])}
