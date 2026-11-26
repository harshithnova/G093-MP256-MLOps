"""Prediction service: python -m uvicorn app.main:app --host 0.0.0.0 --port 8000."""

from datetime import datetime, timezone
from functools import lru_cache
import json
import logging
from pathlib import Path
import sys

import joblib
import pandas as pd
from fastapi import Depends, FastAPI
from pydantic import BaseModel, ConfigDict, Field


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "event": getattr(record, "event", "log"),
            "status": getattr(record, "status", "unknown"),
            "message": record.getMessage(),
        }
        return json.dumps(payload)


logger = logging.getLogger("mp256.api")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(JsonFormatter())
    logger.addHandler(_handler)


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
    try:
        prediction = float(model.predict(row)[0])
    except Exception:
        logger.error("Prediction failed", extra={"event": "prediction", "status": "failure"})
        raise
    logger.info(
        "Prediction completed",
        extra={"event": "prediction", "status": "success"},
    )
    return {"prediction": prediction}
