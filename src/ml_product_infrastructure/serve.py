"""HTTP image API that preprocesses CIFAR images and forwards them to Triton."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any

import httpx
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

TRITON_URL = os.getenv("TRITON_URL", "http://localhost:8000").rstrip("/")
MODEL_NAME = os.getenv("MODEL_NAME", "cifar10_linear")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1")
STATS_PATH = Path(os.getenv("STATS_PATH", "artifacts/serving/stats.json"))
CLASS_NAMES_PATH = Path(os.getenv("CLASS_NAMES_PATH", "artifacts/serving/class_names.json"))


@asynccontextmanager
async def lifespan(application: FastAPI) -> Any:
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    classes = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    mean = np.asarray(stats["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.asarray(stats["std"], dtype=np.float32).reshape(1, 3, 1, 1)
    if mean.shape != (1, 3, 1, 1) or std.shape != (1, 3, 1, 1) or np.any(std <= 0):
        raise ValueError(f"Invalid channel statistics in {STATS_PATH}")
    if len(classes) != 10:
        raise ValueError(f"Expected 10 class names in {CLASS_NAMES_PATH}")
    application.state.mean = mean
    application.state.std = std
    application.state.class_names = classes
    application.state.http = httpx.AsyncClient(timeout=30.0)
    try:
        yield
    finally:
        await application.state.http.aclose()


app = FastAPI(title="CIFAR-10 inference API", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    client: httpx.AsyncClient = app.state.http
    try:
        server = await client.get(f"{TRITON_URL}/v2/health/ready")
        model_url = f"{TRITON_URL}/v2/models/{MODEL_NAME}/versions/{MODEL_VERSION}/ready"
        model = await client.get(model_url)
    except httpx.HTTPError as error:
        raise HTTPException(status_code=503, detail="Triton is unavailable") from error
    if server.status_code != 200 or model.status_code != 200:
        raise HTTPException(status_code=503, detail="Triton or the configured model is not ready")
    return {"status": "ok", "model_name": MODEL_NAME, "model_version": MODEL_VERSION}


@app.post("/predict")
async def predict(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
    if file.content_type not in {"image/png", "image/jpeg"}:
        raise HTTPException(status_code=400, detail="Upload a PNG or JPEG image")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded image is empty")
    try:
        with Image.open(BytesIO(content)) as opened:
            image = opened.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
            pixels = np.asarray(image, dtype=np.float32) / np.float32(255.0)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(status_code=400, detail="Upload a valid PNG or JPEG image") from error

    tensor = np.transpose(pixels, (2, 0, 1))[None, ...]
    tensor = (tensor - app.state.mean) / app.state.std
    payload = {
        "inputs": [
            {
                "name": "input",
                "shape": [1, 3, 32, 32],
                "datatype": "FP32",
                "data": tensor.reshape(-1).tolist(),
            }
        ],
        "outputs": [{"name": "logits"}],
    }
    client: httpx.AsyncClient = app.state.http
    try:
        response = await client.post(
            f"{TRITON_URL}/v2/models/{MODEL_NAME}/versions/{MODEL_VERSION}/infer",
            json=payload,
        )
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise HTTPException(
            status_code=503, detail="Inference request to Triton failed"
        ) from error

    try:
        logits = np.asarray(response.json()["outputs"][0]["data"], dtype=np.float64)
        if logits.shape != (10,) or not np.isfinite(logits).all():
            raise ValueError("Triton returned invalid logits")
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise HTTPException(
            status_code=502, detail="Triton returned an invalid response"
        ) from error
    shifted = logits - np.max(logits)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum()
    class_id = int(np.argmax(probabilities))
    return {
        "class_id": class_id,
        "class_name": app.state.class_names[class_id],
        "probabilities": probabilities.tolist(),
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
    }
