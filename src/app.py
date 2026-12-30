"""FastAPI inference service for phishing and scam message detection."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException

from src.explain import explain_text
from src.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "artifacts" / "pipeline.joblib")))

state: dict[str, Any] = {"pipeline": None, "metrics": None}


def load_artifact(path: Path = ARTIFACT_PATH) -> None:
    if path.exists():
        bundle = joblib.load(path)
        state["pipeline"] = bundle["pipeline"]
        state["metrics"] = bundle["metrics"]
    else:
        state["pipeline"] = None
        state["metrics"] = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_artifact()
    yield


app = FastAPI(
    title="PhishGuard API",
    description="Explainable phishing and scam message detection microservice.",
    version="1.0.0",
    lifespan=lifespan,
)


def _risk_level(prob: float, threshold: float) -> str:
    if prob >= max(0.85, threshold):
        return "high"
    if prob >= min(0.45, threshold):
        return "medium"
    return "low"


def _score_one(text: str) -> PredictResponse:
    pipeline = state["pipeline"]
    metrics = state["metrics"]
    if pipeline is None or metrics is None:
        raise HTTPException(status_code=503, detail="Model artifact not loaded. Run `python -m src.train`.")

    t0 = time.perf_counter()
    prob = float(pipeline.predict_proba([text])[0, 1])
    threshold = float(metrics["threshold"])
    explanation = explain_text(pipeline, text, top_k=5)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return PredictResponse(
        label="phishing" if prob >= threshold else "legitimate",
        phishing_probability=round(prob, 4),
        threshold=round(threshold, 4),
        risk_level=_risk_level(prob, threshold),
        top_trigger_terms=explanation["top_terms"],
        triggered_flags=explanation["triggered_flags"],
        latency_ms=round(elapsed_ms, 3),
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    loaded = state["pipeline"] is not None
    metrics = state["metrics"] or {}
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        model_name=metrics.get("selected_model"),
        model_version=metrics.get("model_version"),
    )


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    if state["metrics"] is None:
        raise HTTPException(status_code=503, detail="Model artifact not loaded.")
    return ModelInfoResponse(metrics=state["metrics"])


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    clean = payload.text.strip()
    if not clean:
        raise HTTPException(status_code=422, detail="text must not be blank.")
    return _score_one(clean)


@app.post("/batch-predict", response_model=BatchPredictResponse)
def batch_predict(payload: BatchPredictRequest) -> BatchPredictResponse:
    results = [_score_one(t.strip()) for t in payload.texts if t.strip()]
    if not results:
        raise HTTPException(status_code=422, detail="texts must contain at least one non-blank string.")
    return BatchPredictResponse(count=len(results), results=results)
