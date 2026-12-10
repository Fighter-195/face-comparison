"""Cache aligned-crop embeddings for the verification study."""

import argparse
import os
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import cv2
import numpy as np
import torch

from dataset import image_paths, read_pairs
from test_models import CUDA_MODELS, MODEL_NAMES, embed_images


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("FACE_STUDY_OUT", ROOT / "runs" / "verification-study")).resolve()
ARC_WEIGHT = ROOT / "models/comparison/ArcFace-R50-buffalo_l.onnx"
STUDY_MODELS = (*MODEL_NAMES, "ArcFace") if ARC_WEIGHT.is_file() else MODEL_NAMES

DATASETS = {
    "CALFW": ("CALFW", "CALFW-fresh"),
    "XQLFW": ("XQLFW", "XQLFW-fresh"),
}


def save_embeddings(output, vectors):
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        with temporary.open("wb") as file:
            np.savez(file, names=np.array(list(vectors)), embeddings=np.stack(list(vectors.values())))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=STUDY_MODELS, default=STUDY_MODELS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--raw-only", action="store_true")
    parser.add_argument("--onnx-cuda", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    torch.set_num_threads(4)

    for model in args.models:
        pending = [name for name in DATASETS if not (args.out / f"{name}_{model}.npz").exists()]
        if args.raw_only:
            pending = []
        raw_pending = [name for name in DATASETS if model == "FaceNet"
                       and not (args.out / f"{name}-raw_FaceNet.npz").exists()]
        if not pending and not raw_pending:
            continue
        device = args.device if model in CUDA_MODELS else "cpu"
        if model in ("ArcFace", "AuraFace") and args.onnx_cuda:
            device = "cuda"
        adapter = import_module(f"recognizers.{model.lower()}")
        kwargs = {"device": device} if model in (*CUDA_MODELS, "ArcFace", "AuraFace") else {}
        embed = adapter.load(ROOT / "models", **kwargs)
        for name in pending:
            dataset, prepared = DATASETS[name]
            folder = ROOT / "datasets" / dataset
            paths = image_paths(folder, ROOT / "runs" / prepared, "detected", read_pairs(folder))
            started = perf_counter()
            print(f"{name} {model} {device}: {len(paths)} images", flush=True)
            vectors = embed_images(paths, embed, show_progress=True)
            output = args.out / f"{name}_{model}.npz"
            save_embeddings(output, vectors)
            print(f"{output.name}: {len(vectors)} embeddings in {perf_counter() - started:.1f}s", flush=True)
        for name in raw_pending:
            print(f"{name} raw FaceNet {device}", flush=True)
            folder = ROOT / "datasets" / DATASETS[name][0]
            paths = image_paths(folder, None, "raw", read_pairs(folder))
            vectors = embed_images(paths, embed, center_crop=True, show_progress=True)
            save_embeddings(args.out / f"{name}-raw_FaceNet.npz", vectors)
        del embed
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
