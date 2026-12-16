"""FastAPI inference service for the Fashion-MNIST CNN (ONNX Runtime backend)."""
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.model import OnnxClassifier
from app.monitoring import log_request, utc_now
from app.preprocess import CLASS_NAMES, InputValidationError, input_hash, to_batch, validate_image

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "models" / "fashion_cnn.onnx"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    # The model is loaded exactly once, when the service starts.
    app.state.model = OnnxClassifier(MODEL_PATH)
    yield


app = FastAPI(title="Fashion-MNIST inference service", version="1.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    image: List[List[float]]  # 28 x 28, float values in [0, 1]


class PredictResponse(BaseModel):
    probabilities: List[float]
    predicted_class: int
    predicted_label: str
    confidence: float
    latency_ms: float


@app.exception_handler(RequestValidationError)
async def bad_request_handler(request: Request, exc: RequestValidationError):
    """Return a clear 400 (instead of FastAPI's default 422) for malformed requests."""
    first = exc.errors()[0]
    where = ".".join(str(p) for p in first.get("loc", ()) if p != "body") or "body"
    return JSONResponse(status_code=400, content={"detail": f"invalid request ({where}): {first.get('msg')}"})


@app.get("/health")
def health(request: Request):
    model = getattr(request.app.state, "model", None)
    return {
        "status": "ok" if model is not None else "unavailable",
        "model_loaded": model is not None,
        "model_file": MODEL_PATH.name,
        "input": "28x28 float32 in [0, 1]",
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request):
    start = time.perf_counter()
    try:
        image = validate_image(payload.image)
    except InputValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    probs = request.app.state.model.predict(to_batch(image))[0]
    pred = int(np.argmax(probs))
    confidence = float(probs[pred])
    latency_ms = (time.perf_counter() - start) * 1000

    log_request({
        "time": utc_now(),
        "input_hash": input_hash(image),
        "prediction": pred,
        "confidence": round(confidence, 6),
        "latency_ms": round(latency_ms, 4),
        "input_mean": round(float(image.mean()), 6),  # feature used for drift detection
    })
    return PredictResponse(
        probabilities=[float(p) for p in probs],
        predicted_class=pred,
        predicted_label=CLASS_NAMES[pred],
        confidence=confidence,
        latency_ms=latency_ms,
    )
