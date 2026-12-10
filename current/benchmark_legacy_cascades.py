"""Time the two calibrated IR-101 policies on a fixed held-out draw per dataset."""

import argparse
import csv
from pathlib import Path
from time import perf_counter, process_time

import cv2
import numpy as np
import psutil
import torch

from compare_two_images import center_crop, detect_and_align, load_opencv_models, score_images
from dataset import read_pairs, write_csv
from recognizers import adafaceir101, edgeface, facenet


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "runs/verification-audit"


def measure(dataset, policy, detector, aligner, primary, fallback, reviewer):
    with (AUDIT / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        row = next(r for r in csv.DictReader(stream) if
                   (r["dataset"], r["model"], r["protocol"], r["operating"]) ==
                   (dataset, policy, "identity_disjoint", "balanced"))
    primary_cutoff = float(row["threshold"])
    secondary_cutoff = float(row["secondary_threshold"])
    fallback_cutoff = float(row["fallback_threshold"]) if reviewer else secondary_cutoff
    folder = ROOT / "datasets" / dataset
    pairs = {p["pair_id"]: p for p in read_pairs(folder)}
    key = f"{policy}|cascade|balanced"
    with np.load(AUDIT / f"{dataset}.heldout.npz", allow_pickle=False) as cache:
        sampled = np.random.default_rng(52).choice(len(cache["pair_ids"]), 64, replace=False)
        fixtures = []
        for i in sampled:
            pair = pairs[str(cache["pair_ids"][i])]
            images = [(folder / "raw" / pair[key]).read_bytes() for key in ("image_a", "image_b")]
            fixtures.append((images, cache[f"route|{key}"][i], cache[f"decision|{key}"][i]))

    def run(images):
        started, cpu = perf_counter(), process_time()
        images = [cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) for data in images]
        crops = [detect_and_align(image, detector, aligner)[0] for image in images]
        if any(crop is None for crop in crops):
            route, cutoff = "raw_fallback", fallback_cutoff
            score = score_images(fallback, *map(center_crop, images), "FaceNet", "cpu")[0]
        else:
            route, cutoff = "primary", primary_cutoff
            score = score_images(primary, *crops, "AdaFace IR-101", "cpu")[0]
            if reviewer and abs(score - primary_cutoff) < .02:
                route, cutoff = "review", secondary_cutoff
                score = score_images(reviewer, *crops, "EdgeFace", "cpu")[0]
        return route, score >= cutoff, (perf_counter() - started) * 1000, (process_time() - cpu) * 1000

    for images, _, _ in fixtures[:4]:
        run(images)
    results, rss = [], []
    process = psutil.Process()
    for images, expected_route, expected_decision in fixtures:
        route, accept, elapsed, cpu = run(images)
        if route != expected_route or accept != expected_decision:
            raise AssertionError(f"{dataset} live cascade route or decision differs from saved policy")
        rss.append(process.memory_info().rss)
        results.append((route, elapsed, cpu))
    elapsed = np.array([r[1] for r in results])
    cpu = np.array([r[2] for r in results])
    return dict(dataset=dataset, model=policy, attempts=len(results),
                primary=sum(r[0] == "primary" for r in results), review=sum(r[0] == "review" for r in results),
                fallback=sum(r[0] == "raw_fallback" for r in results),
                processing_p50_ms=np.median(elapsed), processing_p95_ms=np.quantile(elapsed, .95, method="inverted_cdf"),
                cpu_mean_ms=cpu.mean(), process_core_pct=100 * cpu.sum() / elapsed.sum(),
                rss_max_mib=max(rss) / (1024 * 1024))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model_dir = ROOT / "models"
    detector, aligner = load_opencv_models()[0]
    primary = adafaceir101.load(model_dir, device="cpu")
    fallback = facenet.load(model_dir, device="cpu")
    reviewer = edgeface.load(model_dir, device="cpu") if args.review else None
    policy = ("AdaFaceIR101 + EdgeFace review + FaceNet fallback" if args.review
              else "AdaFaceIR101 + FaceNet fallback")
    results = []
    for dataset in ("CALFW", "XQLFW"):
        result = measure(dataset, policy, detector, aligner, primary, fallback, reviewer)
        results.append(result)
        print(result, flush=True)
    suffix = "review" if args.review else "fallback"
    write_csv(AUDIT / f"legacy_cascade_processing_{suffix}.csv", results)


if __name__ == "__main__":
    main()
