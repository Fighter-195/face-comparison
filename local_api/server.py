"""Serve the benchmarked XQLFW FaceTransformer policy over loopback."""

import argparse
from asyncio import Semaphore
from contextlib import asynccontextmanager
import os
from pathlib import Path
import sys
from time import perf_counter, process_time

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "12000000")

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
if not (HERE / "face_transformer_runtime.py").is_file():
    sys.path.insert(0, str(HERE.parent / "current"))

from face_transformer_runtime import FaceTransformer
from fetch_models import FILES, matches


CUTOFFS = {"aligned": 0.7791965007781982, "raw_fallback": 0.6983886957168579}
MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 12_000_000
PROCESS = psutil.Process()
MIB = 1024 * 1024
DEFAULT_MAX_PENDING = 8


def max_pending(value):
    capacity = int(value)
    if capacity < 1:
        raise ValueError("max pending must be at least 1")
    return capacity


@asynccontextmanager
async def lifespan(app):
    model_dir = Path(os.getenv("FACE_TRANSFORMER_MODELS", str(HERE / "models"))).resolve()
    started = perf_counter()
    before = PROCESS.memory_info().rss
    for name in ("face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx"):
        if not matches(model_dir / name, FILES[name][1]):
            raise RuntimeError(f"Missing or mismatched {name}. Run Setup.cmd or check FACE_TRANSFORMER_MODELS.")
    pipeline = FaceTransformer(model_dir, model_dir, model_dir / "FaceTransformerOctupletLoss.onnx")
    with pipeline.make_mesh() as mesh:
        app.state.pipeline = pipeline
        app.state.mesh = mesh
        app.state.inference = Semaphore(1)
        app.state.pending = 0
        app.state.max_pending = max_pending(os.getenv("FACE_TRANSFORMER_MAX_PENDING", DEFAULT_MAX_PENDING))
        app.state.load_ms = (perf_counter() - started) * 1000
        app.state.ready_delta_mib = (PROCESS.memory_info().rss - before) / MIB
        yield


app = FastAPI(title="FaceTransformer local comparison", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(HERE / "index.html")


@app.get("/health")
def health():
    return {"status": "ready", "profile": "XQLFW center retry", "cutoffs": CUTOFFS,
            "inference_slots_per_worker": 1, "max_pending_per_worker": app.state.max_pending}


@app.get("/usage")
def usage():
    memory = PROCESS.memory_info()
    cpu = PROCESS.cpu_times()
    return {
        "startup_ms": app.state.load_ms,
        "startup_rss_delta_mib": app.state.ready_delta_mib,
        "rss_mib": memory.rss / MIB,
        "peak_rss_mib": getattr(memory, "peak_wset", memory.rss) / MIB if os.name == "nt" else None,
        "process_cpu_seconds": cpu.user + cpu.system,
        "pending_comparisons": app.state.pending,
    }


def decode(upload):
    data = upload.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Each image can be at most 12 MiB.")
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    except cv2.error as error:
        raise HTTPException(400, "Image decoding failed or exceeds the pixel limit.") from error
    if image is None:
        raise HTTPException(400, "Upload two valid images.")
    if image.shape[0] * image.shape[1] > MAX_PIXELS:
        raise HTTPException(413, "Each image can be at most 12 megapixels.")
    return image


def process_pair(received, uploads):
    started = perf_counter()
    cpu = process_time()
    images = [decode(upload) for upload in uploads]
    route, score, cutoff, same = app.state.pipeline.compare(images, app.state.mesh, CUTOFFS)
    cpu_ms = (process_time() - cpu) * 1000
    wall_ms = (perf_counter() - started) * 1000
    return {
        "verdict": "SAME_PERSON" if same else "DIFFERENT_PERSON",
        "model": "FaceTransformerOctupletLoss",
        "route": route,
        "similarity_score": score,
        "cutoff_score": cutoff,
        "metrics": {
            "queue_ms": (started - received) * 1000,
            "processing_ms": wall_ms,
            "process_cpu_ms": cpu_ms,
            "rss_mib": PROCESS.memory_info().rss / MIB,
        },
    }


@app.post("/compare")
async def compare(image_a: UploadFile = File(...), image_b: UploadFile = File(...)):
    received = perf_counter()
    state = app.state
    if state.pending >= state.max_pending:
        raise HTTPException(503, "Comparison queue is full. Retry shortly.", headers={"Retry-After": "1"})
    state.pending += 1
    try:
        async with state.inference:
            return await run_in_threadpool(process_pair, received, (image_a, image_b))
    finally:
        state.pending -= 1


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-pending", type=max_pending, default=DEFAULT_MAX_PENDING,
                        help="maximum admitted comparisons per worker, including the active request")
    args = parser.parse_args()
    os.environ["FACE_TRANSFORMER_MAX_PENDING"] = str(args.max_pending)
    uvicorn.run(app, host="127.0.0.1", port=args.port)
