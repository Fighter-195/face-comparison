import argparse
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np
import torch

from dataset import image_paths, read_pairs, write_csv


DEFAULT_MODELS = ("SFace", "FaceNet", "AdaFace", "EdgeFace")
MODEL_NAMES = (*DEFAULT_MODELS, "AuraFace")
PAIR_COLUMNS = ("pair_id", "fold_id", "is_same", "image_a", "image_b")
BATCH_SIZE = 32


def embed_images(paths, embed, center_crop=False):
    embeddings = {}
    names = list(paths)
    for start in range(0, len(names), BATCH_SIZE):
        batch = []
        for name in names[start:start + BATCH_SIZE]:
            image = cv2.imread(str(paths[name]))
            if image is not None:
                if center_crop:
                    height, width = image.shape[:2]
                    size = min(height, width)
                    top, left = (height - size) // 2, (width - size) // 2
                    image = image[top:top + size, left:left + size]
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mode", choices=["detected", "aligned", "raw"], default="detected")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=DEFAULT_MODELS)
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--limit", type=int, help="Score the first N selected rows for a quick check")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    cv2.setNumThreads(2)
    torch.set_num_threads(4)

    pairs = read_pairs(args.dataset, args.folds)[:args.limit]
    paths = image_paths(args.dataset, args.out, args.mode, pairs)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        adapter = import_module(f"recognizers.{name.lower()}")
        embeddings = embed_images(paths, adapter.load(args.project / "models"),
                                  center_crop=args.mode == "raw")
        rows = score_pairs(pairs, embeddings)
        filename = args.out / f"{args.mode}_{name}.csv"
        write_csv(filename, rows)
        print(f"{name}: {len(embeddings)} images embedded, {len(rows)} pair rows in {filename.name}",
              flush=True)


if __name__ == "__main__":
    main()
