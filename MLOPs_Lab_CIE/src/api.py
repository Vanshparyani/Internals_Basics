"""
Task 3 — FastAPI Serving
  POST /infer  — accept features, return prediction
  GET  /health — {"status": "operational", "service": "BallotCast API"}
  Port: 9000
"""

import json
import os
import pickle
import sys

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# ── load model ─────────────────────────────────────────────────────────────
if not os.path.exists(MODEL_PATH):
    print(f"ERROR: Model not found at {MODEL_PATH}", file=sys.stderr)
    sys.exit(1)

with open(MODEL_PATH, "rb") as f:
    MODEL = pickle.load(f)

# ── app ────────────────────────────────────────────────────────────────────
app = FastAPI(title="BallotCast API", version="1.0")


class VoterFeatures(BaseModel):
    constituency_population: float = Field(..., ge=50000, le=500000)
    candidates_count: int = Field(..., ge=3, le=15)
    literacy_rate: float = Field(..., ge=50.0, le=95.0)
    is_urban: int = Field(..., ge=0, le=1)

    @field_validator("is_urban")
    @classmethod
    def validate_is_urban(cls, v):
        if v not in (0, 1):
            raise ValueError("is_urban must be 0 or 1")
        return v


class PredictionResponse(BaseModel):
    prediction: float


@app.get("/health")
def health():
    return {"status": "operational", "service": "BallotCast API"}


@app.post("/infer", response_model=PredictionResponse)
def infer(features: VoterFeatures):
    X = np.array([[
        features.constituency_population,
        features.candidates_count,
        features.literacy_rate,
        features.is_urban,
    ]])
    pred = float(MODEL.predict(X)[0])
    pred = round(pred, 4)
    return {"prediction": pred}


# ── save step3 result on startup ───────────────────────────────────────────
def save_step3_result():
    """Run a test inference and persist results/step3_s4.json."""
    test_input = {
        "constituency_population": 300034,
        "candidates_count": 8,
        "literacy_rate": 77.6,
        "is_urban": 1,
    }
    X = np.array([[
        test_input["constituency_population"],
        test_input["candidates_count"],
        test_input["literacy_rate"],
        test_input["is_urban"],
    ]])
    prediction = round(float(MODEL.predict(X)[0]), 4)

    result = {
        "health_endpoint": "/health",
        "predict_endpoint": "/infer",
        "port": 9000,
        "health_response": {"status": "operational", "service": "BallotCast API"},
        "test_input": test_input,
        "prediction": prediction,
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    result_path = os.path.join(RESULTS_DIR, "step3_s4.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Step 3 result saved: {result_path}")
    print(f"Test prediction: {prediction}")


@app.on_event("startup")
async def startup_event():
    save_step3_result()


if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=9000, reload=False)
