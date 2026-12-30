"""Pydantic schemas for the PhishGuard API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000, description="Email or SMS message text.")


class PredictResponse(BaseModel):
    label: Literal["phishing", "legitimate"]
    phishing_probability: float = Field(..., ge=0.0, le=1.0)
    threshold: float = Field(..., ge=0.0, le=1.0)
    risk_level: Literal["low", "medium", "high"]
    top_trigger_terms: list[str]
    triggered_flags: list[str]
    latency_ms: float


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=100)


class BatchPredictResponse(BaseModel):
    count: int
    results: list[PredictResponse]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: str | None = None
    model_version: str | None = None


class ModelInfoResponse(BaseModel):
    metrics: dict[str, Any]
