import argparse
from importlib import import_module
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch

from dataset import image_paths, read_pairs, write_csv


DEFAULT_MODELS = ("SFace", "FaceNet", "AdaFace", "EdgeFace")
MODEL_NAMES = (*DEFAULT_MODELS, "AuraFace", "AdaFaceIR101")
CUDA_MODELS = ("FaceNet", "AdaFace", "AdaFaceIR101", "EdgeFace")
PAIR_COLUMNS = ("pair_id", "fold_id", "is_same", "image_a", "image_b")
BATCH_SIZE = 32


def embed_images(
    paths, embed, center_crop=False, grayscale=False,
    batch_size=BATCH_SIZE, show_progress=False
):
    embeddings = {}
    names = list(paths)
    next_update = monotonic() + 5
    for start in range(0, len(names), batch_size):
        batch = []
        for name in names[start:start + batch_size]:
            image = cv2.imread(str(paths[name]))
            if image is not None:
                if center_crop:
                    height, width = image.shape[:2]
                    size = min(height, width)
                    top, left = (height - size) // 2, (width - size) // 2
                    image = image[top:top + size, left:left + size]
                if grayscale:
                    image = cv2.cvtColor(
                        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR
                    )
                batch.append((name, image))
        if not batch:
            continue

        features = embed([image for _, image in batch])
        if len(features) != len(batch):
            raise ValueError("The model did not return one embedding per image.")
        for (name, _), feature in zip(batch, features):
            vector = feature.reshape(-1)
            length = np.linalg.norm(vector)
            if np.isfinite(length) and length > 0:
                embeddings[name] = vector / length
        checked = min(start + batch_size, len(names))
        if show_progress and checked < len(names) and monotonic() >= next_update:
            print(f"  Checked {checked:,}/{len(names):,} images", flush=True)
            next_update = monotonic() + 5
    return embeddings


def score_pairs(pairs, embeddings):
    rows = []
    for pair in pairs:
        first = embeddings.get(pair["image_a"])
        second = embeddings.get(pair["image_b"])
        score = ""
        if first is not None and second is not None:
            score = float(np.clip(np.dot(first, second), -1, 1))
        row = {key: pair[key] for key in PAIR_COLUMNS}
        row["score"] = score
        rows.append(row)
    return rows


def main():
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=project_root)
    parser.add_argument("--dataset", type=Path, default=project_root / "datasets" / "CALFW")
    parser.add_argument("--out", type=Path, help="Output folder (default: CALFW-fresh or CALFW-cuda in runs/)")
    parser.add_argument("--prepared", type=Path, help="Read existing YuNet crops and detections from this folder")
    parser.add_argument("--mode", choices=["detected", "aligned", "raw"], default="detected")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=DEFAULT_MODELS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Use CUDA for the PyTorch recognizers; SFace and AuraFace use CPU")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--limit", type=int, help="Score the first N selected rows for a quick check")
    parser.add_argument(
        "--grayscale",
        action="store_true",
        help="Convert each detector/aligned crop to grayscale and replicate it into three channels.",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.device == "cuda":
        if not set(args.models).intersection(CUDA_MODELS):
            parser.error("--device cuda requires a PyTorch recognizer in --models.")
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable. Use CUDA-enabled PyTorch in .venv-cuda; see current/README.md.")

    fresh_run = project_root / "runs" / "CALFW-fresh"
    if args.grayscale:
        suffix = "-cuda" if args.device == "cuda" else ""
        default_out = project_root / "runs" / f"CALFW-grayscale{suffix}"
    else:
        default_out = project_root / "runs" / "CALFW-cuda" if args.device == "cuda" else fresh_run
    output = args.out or default_out
    prepared = args.prepared or (
        fresh_run if args.device == "cuda" or args.grayscale else output
    )
    cv2.setNumThreads(2)
    torch.set_num_threads(4)

    pairs = read_pairs(args.dataset, args.folds)[:args.limit]
    paths = image_paths(args.dataset, prepared, args.mode, pairs)
    output.mkdir(parents=True, exist_ok=True)
    weights = args.project / "models"
    for name in args.models:
        adapter = import_module(f"recognizers.{name.lower()}")
        device = args.device if name in CUDA_MODELS else "cpu"
        print(f"{name} ({device}): loading model for {len(paths):,} images "
              f"(batch size {args.batch_size}, grayscale={args.grayscale})", flush=True)
        embed = adapter.load(weights, device=device) if name in CUDA_MODELS else adapter.load(weights)
        embeddings = embed_images(paths, embed, center_crop=args.mode == "raw",
                                  grayscale=args.grayscale, batch_size=args.batch_size,
                                  show_progress=True)
        del embed
        rows = score_pairs(pairs, embeddings)
        filename = output / f"{args.mode}_{name}.csv"
        write_csv(filename, rows)
        print(f"{name} ({device}): {len(embeddings)} images embedded, "
              f"{len(rows)} pair rows in {filename.name}",
              flush=True)


if __name__ == "__main__":
    main()
