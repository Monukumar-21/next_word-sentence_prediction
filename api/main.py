from __future__ import annotations

import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from uuid import uuid4

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from api.config import get_settings
from api.schemas import HealthResponse, PredictRequest, PredictResponse
from src.inference.service import PredictionService
from src.utils.logger import configure_logging, get_logger


settings = get_settings()
logger = get_logger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(settings.log_level)
    service = PredictionService(
        model_dir=settings.model_dir,
        tokenizer_path=settings.tokenizer_path,
        preferred_device=settings.preferred_device,
    )

    try:
        service.load()
        logger.info("Prediction service loaded models=%s", service.available_models)
    except FileNotFoundError as exc:
        logger.warning("Startup completed without tokenizer/models: %s", exc)

    app.state.service = service
    yield


app = FastAPI(
    title="Next Word Prediction API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    request_id = str(uuid4())
    logger.exception("Unhandled API error request_id=%s path=%s", request_id, request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "request_id": request_id,
        },
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    service: PredictionService = app.state.service
    health_data = service.health()
    status = "healthy" if health_data["model_count"] > 0 else "degraded"
    return HealthResponse(
        status=status,
        loaded_models=health_data["loaded_models"],
        model_count=health_data["model_count"],
        device=health_data["device"],
        gpu_available=torch.cuda.is_available(),
        timestamp=datetime.now(timezone.utc),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    service: PredictionService = app.state.service

    if payload.max_words > settings.max_words_limit:
        raise HTTPException(
            status_code=422,
            detail=f"max_words exceeds configured limit={settings.max_words_limit}",
        )

    if payload.model not in service.available_models:
        raise HTTPException(
            status_code=404,
            detail=f"Requested model is unavailable. Available models={service.available_models}",
        )

    started = time.perf_counter()
    try:
        result = service.predict(
            text=payload.text,
            model=payload.model,
            max_words=payload.max_words,
            temperature=payload.temperature,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    latency_ms = (time.perf_counter() - started) * 1000.0
    logger.info(
        "prediction model=%s max_words=%s latency_ms=%.2f",
        payload.model,
        payload.max_words,
        latency_ms,
    )

    return PredictResponse(
        model=result["model"],
        seed_text=result["seed_text"],
        next_words=result["next_words"],
        generated_text=result["generated_text"],
        inference_ms=round(latency_ms, 3),
        timestamp=datetime.now(timezone.utc),
    )
