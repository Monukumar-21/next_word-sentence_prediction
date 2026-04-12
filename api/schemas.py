from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500, description="Seed text for generation")
    model: Literal["rnn", "lstm", "gru"] = Field(default="lstm")
    max_words: int = Field(default=5, ge=1, le=100)
    temperature: float = Field(default=1.0, gt=0.0, le=2.0)


class PredictResponse(BaseModel):
    model: str
    seed_text: str
    next_words: list[str]
    generated_text: str
    inference_ms: float
    timestamp: datetime


class HealthResponse(BaseModel):
    status: str
    loaded_models: list[str]
    model_count: int
    device: str
    gpu_available: bool
    timestamp: datetime
