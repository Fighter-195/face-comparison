import argparse
from contextlib import asynccontextmanager
from pathlib import Path
import sys
import threading
from time import perf_counter, process_time
from typing import Literal

import cv2
import numpy as np
import psutil
import torch
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

CURRENT = Path(__file__).resolve().parent
sys.path.insert(0, str(CURRENT))
import compare_two_images as comparator


CALIBRATION = CURRENT / "local_api_calibration.json"


MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 30_000_000
# YuNet stores each image's dimensions on the shared detector.
MODEL_LOCK = threading.Lock()
PROCESS = psutil.Process()


def mib(byte_count: int) -> float:
    return round(byte_count / (1024 * 1024), 2)


class ComparisonMetrics(BaseModel):
    model: str
    processing_time_ms: float
    process_cpu_time_ms: float
    process_cpu_percent: float
    process_rss_mib: float


class CompareResponse(BaseModel):
    similarity_score: float
    cutoff_score: float
    verdict: Literal["SAME_PERSON", "DIFFERENT_PERSON"]
    metrics: ComparisonMetrics


@asynccontextmanager
async def lifespan(app: FastAPI):
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    app.state.before_preload_rss_mib = mib(PROCESS.memory_info().rss)
    app.state.preload_summary = comparator.preload_models(
        "cpu", CALIBRATION
    )
    app.state.ready_rss_mib = mib(PROCESS.memory_info().rss)
    yield


app = FastAPI(
    title="Local Face Comparison API",
    description="CPU-only face comparison. Uploaded images are not retained by the application.",
    version="1.1.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


def decode_upload(upload: UploadFile, field_name: str) -> np.ndarray:
    data = upload.file.read(MAX_IMAGE_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail=f"{field_name} is empty.")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail=f"{field_name} exceeds the 12 MiB limit.")

    encoded = np.frombuffer(data, dtype=np.uint8)
    try:
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise HTTPException(status_code=400, detail=f"{field_name} is not a valid image.") from error
    if image is None:
        raise HTTPException(status_code=400, detail=f"{field_name} is not a valid image.")
    if image.shape[0] * image.shape[1] > MAX_IMAGE_PIXELS:
        raise HTTPException(status_code=413, detail=f"{field_name} has too many pixels.")
    return image


def compare_uploads(image_a: UploadFile, image_b: UploadFile) -> CompareResponse:
    with MODEL_LOCK:
        started = perf_counter()
        cpu_started = process_time()
        first = decode_upload(image_a, "image_a")
        second = decode_upload(image_b, "image_b")
        result = comparator.run_images(first, second, "cpu", CALIBRATION)
        cpu_seconds = process_time() - cpu_started
        seconds = perf_counter() - started
        return CompareResponse(
            similarity_score=result["similarity_score"],
            cutoff_score=result["decision_cutoff"],
            verdict=result["decision"],
            metrics=ComparisonMetrics(
                model=result["decision_model"],
                processing_time_ms=round(seconds * 1000, 2),
                process_cpu_time_ms=round(cpu_seconds * 1000, 2),
                process_cpu_percent=round(100 * cpu_seconds / seconds, 1),
                process_rss_mib=mib(PROCESS.memory_info().rss),
            ),
        )


@app.get("/health")
def health() -> dict:
    return {"status": "ready"}


@app.get("/usage")
async def usage(request: Request) -> dict:
    state = request.app.state
    memory = PROCESS.memory_info()
    peak_rss = getattr(memory, "peak_wset", None)
    preload = state.preload_summary
    return {
        "device": preload["device"],
        "logical_cpus": psutil.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "opencv_threads": cv2.getNumThreads(),
        "model_weights_mib": mib(sum(model["file_bytes"] for model in preload["model_details"].values())),
        "preload_time_ms": preload["preload_total_ms"],
        "before_preload_rss_mib": state.before_preload_rss_mib,
        "ready_rss_mib": state.ready_rss_mib,
        "current_rss_mib": mib(memory.rss),
        "peak_rss_mib": mib(peak_rss) if peak_rss is not None else None,
    }


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return (CURRENT / "local_api.html").read_text(encoding="utf-8")


@app.post("/compare", response_model=CompareResponse)
async def compare(
    image_a: UploadFile = File(..., description="First image"),
    image_b: UploadFile = File(..., description="Second image"),
) -> CompareResponse:
    return await run_in_threadpool(compare_uploads, image_a, image_b)


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the local CPU face comparison API.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=args.port, workers=1)
