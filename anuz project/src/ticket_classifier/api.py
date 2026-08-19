from __future__ import annotations

import os
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ticket_classifier.config import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    MAX_MESSAGE_CHARS,
)
from ticket_classifier.predict import MessageValidationError, load_model, predict

app = FastAPI(title="Support Ticket Classifier", version="0.1.0")
_model = None


class PredictRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)
    use_llm_fallback: bool = False


class PredictResponse(BaseModel):
    category: str
    confidence: float
    source: str
    probabilities: dict


def get_model():
    global _model
    if _model is None:
        try:
            _model = load_model()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _model


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(payload: PredictRequest) -> PredictResponse:
    threshold = float(os.getenv("LLM_CONFIDENCE_THRESHOLD", DEFAULT_CONFIDENCE_THRESHOLD))
    margin = float(os.getenv("LLM_MARGIN_THRESHOLD", DEFAULT_MARGIN_THRESHOLD))
    try:
        result = predict(
            payload.message,
            model=get_model(),
            use_llm_fallback=payload.use_llm_fallback,
            confidence_threshold=threshold,
            margin_threshold=margin,
        )
    except MessageValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PredictResponse(
        category=result.category,
        confidence=result.confidence,
        source=result.source,
        probabilities=result.probabilities,
    )


def create_app(model: Optional[object] = None) -> FastAPI:
    global _model
    if model is not None:
        _model = model
    return app
