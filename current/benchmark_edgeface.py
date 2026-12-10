"""Measure EdgeFace on existing YuNet crops, including per-batch file reads."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import islice
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np
import torch

from dataset import image_paths, read_pairs
from recognizers.edgeface import load_network
from recognizers.preprocess import image_batch


def prepare(paths):
    images = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"Cannot read benchmark crop: {path}")
        images.append(image)
    return torch.from_numpy(image_batch(images))


def prepared_batches(batches, executor):
    if executor is None:
        yield from map(prepare, batches)
        return
    pending = executor.submit(prepare, next(batches))
    for paths in batches:
        pixels = pending.result()
        pending = executor.submit(prepare, paths)
        yield pixels
    yield pending.result()


@torch.inference_mode()
def measure(network, paths, size, device, executor=None):
    batches = (paths[start:start + size] for start in range(0, len(paths), size))
    started = perf_counter()
    outputs = []
    for pixels in prepared_batches(batches, executor):
        outputs.append(network(pixels.to(device)).cpu().numpy())
    elapsed = perf_counter() - started
    return elapsed, np.concatenate(outputs)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops-run", type=Path, default=root / "runs" / "CALFW-fresh")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", nargs="+", choices=("cpu", "cuda"), default=["cpu", "cuda"])
    parser.add_argument("--batches", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument("--images", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.images, args.repeats, *args.batches) < 1:
        parser.error("Image count, repeat count and batch sizes must be positive.")
    if "cuda" in args.devices and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment.")

    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    dataset = root / "datasets" / "CALFW"
    crops = image_paths(dataset, args.crops_run, "detected", read_pairs(dataset))
    paths = list(islice(crops.values(), args.images))
    if not paths:
        parser.error("The selected detection manifest has no usable crops.")

    args.out.mkdir(parents=True, exist_ok=True)
    reference_path = args.out / "reference.npz"
    # Keep the reference tied to the exact ordered input list across processes.
    names = [str(path.resolve()) for path in paths]
    reference = None
    if reference_path.exists():
        with np.load(reference_path) as saved:
            if saved["paths"].tolist() != names:
                parser.error("The existing reference uses different crops. Use a fresh --out.")
            reference = saved["embeddings"]

    for device in args.devices:
        network = load_network(root / "models", device)
        gpu = torch.cuda.get_device_name() if device == "cuda" else ""
        with (args.out / f"edgeface-{device}.csv").open("x", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["device", "gpu", "torch_version", "batch", "prefetch", "images",
                             "median_seconds", "images_per_second", "max_abs_embedding_delta",
                             "peak_cuda_mib", "repeat_seconds"])
            with ThreadPoolExecutor(max_workers=1) as executor:
                for size in args.batches:
                    for prefetch in (False, True):
                        worker = executor if prefetch else None
                        measure(network, paths[:size], size, device, worker)
                        if gpu:
                            torch.cuda.reset_peak_memory_stats()
                        timings = []
                        for _ in range(args.repeats):
                            elapsed, embeddings = measure(network, paths, size, device, worker)
                            timings.append(elapsed)
                        if not np.isfinite(embeddings).all():
                            raise ValueError("EdgeFace produced nonfinite embeddings.")
                        if reference is None:
                            reference = embeddings
                            np.savez(reference_path, paths=names, embeddings=reference)
                        delta = float(np.max(np.abs(reference - embeddings)))
                        seconds = median(timings)
                        peak = torch.cuda.max_memory_allocated() / 2**20 if gpu else ""
                        writer.writerow([device, gpu, torch.__version__, size, prefetch, len(paths),
                                         round(seconds, 4), round(len(paths) / seconds, 2), delta,
                                         peak, " ".join(f"{value:.4f}" for value in timings)])
                        file.flush()
                        print(f"{device} batch {size} prefetch={prefetch}: "
                              f"{seconds:.2f}s, {len(paths) / seconds:.1f} images/s", flush=True)
        del network


if __name__ == "__main__":
    main()
