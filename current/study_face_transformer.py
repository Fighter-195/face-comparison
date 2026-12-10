"""Evaluate the released cross-resolution FaceTransformer on held-out pairs."""

import argparse
from time import perf_counter, process_time

import cv2
import numpy as np

from dataset import image_names, read_pairs, write_csv
from face_transformer_runtime import FaceTransformer, align_with_backups, center_crop, retry_image
from study_embeddings import ROOT
from study_evaluate import decision, metrics, split_identity, threshold
from study_integrity import check_metrics
from study_preprocessing_ablation import paired_scores

OUT = ROOT / "runs/verification-audit"
CHECKPOINT = OUT / "face-transformer/FaceTransformerOctupletLoss.onnx"
def time_and_verify(dataset, pairs, mesh, yunet, intel, aligner, embedding, test):
    paths = OUT / f"{dataset.name}_face_transformer_vectors_center_retry.npz"
    with np.load(paths, allow_pickle=False) as data:
        aligned = dict(zip(data["aligned_names"], data["aligned_vectors"]))
        complete = dict(zip(data["complete_names"], data["complete_vectors"]))
    test_pairs = [pair for pair, keep in zip(pairs, test) if keep]
    sample = np.random.default_rng(42).choice(len(test_pairs), 48, replace=False)
    fixtures = [(test_pairs[i], [(dataset / "raw" / test_pairs[i][key]).read_bytes()
                                for key in ("image_a", "image_b")]) for i in sample]
    import csv

    with (OUT / f"{dataset.name}_face_transformer_center_retry.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        policy = next(r for r in csv.DictReader(stream) if r["preprocessing"] == "separate aligned and raw cutoffs")
    threshold_aligned, threshold_raw = float(policy["cutoff"]), float(policy["raw_cutoff"])
    low_confidence = cv2.FaceDetectorYN.create(str(ROOT / "models/face_detection_yunet_2023mar.onnx"),
                                               "", (320, 320), .65)

    def run(data):
        start, cpu_start = perf_counter(), process_time()
        vectors, validity = [], []
        for jpeg in data:
            image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            crop, _ = align_with_backups(image, mesh, yunet, intel, aligner)
            if crop is None:
                crop, _ = align_with_backups(retry_image(image), mesh, low_confidence, intel, aligner)
            validity.append(crop is not None)
            if crop is None:
                crop = cv2.resize(center_crop(image), (112, 112))
            vectors.append(embedding(crop))
        score = float(np.clip(np.dot(*vectors), -1, 1))
        pair_aligned = all(validity)
        verdict = score >= (threshold_aligned if pair_aligned else threshold_raw)
        return (perf_counter() - start) * 1000, (process_time() - cpu_start) * 1000, pair_aligned, score, verdict

    for _, data in fixtures[:4]:
        run(data)
    timings = []
    for pair, data in fixtures * 2:
        wall, cpu, pair_aligned, score, verdict = run(data)
        names = pair["image_a"], pair["image_b"]
        expected_aligned = all(name in aligned for name in names)
        expected_score = float(np.clip(np.dot(*(complete[name] for name in names)), -1, 1))
        expected_decision = expected_score >= (threshold_aligned if expected_aligned else threshold_raw)
        if pair_aligned != expected_aligned or verdict != expected_decision:
            raise AssertionError(f"Live replay differs from cache for pair {pair['pair_id']}")
        timings.append((wall, cpu, pair_aligned, abs(score - expected_score)))
    values = np.array(timings)
    row = dict(dataset=dataset.name, requests=len(values), aligned=int(values[:, 2].sum()),
               raw_fallback=int((1-values[:, 2]).sum()), wall_p50_ms=float(np.median(values[:, 0])),
               wall_p95_ms=float(np.percentile(values[:, 0], 95)),
               cpu_mean_ms=float(values[:, 1].mean()), max_score_delta=float(values[:, 3].max()))
    write_csv(OUT / f"{dataset.name}_face_transformer_timing.csv", [row])
    print(row, flush=True)


def main():
    import mediapipe as mp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("XQLFW", "CALFW"), default="XQLFW")
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--center-retry", action="store_true")
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    dataset = ROOT / "datasets" / args.dataset
    partitions = (0,) if args.fit_only else (1, 2)
    pairs = [p for p in read_pairs(dataset)
             if split_identity(p["image_a"]) == split_identity(p["image_b"]) in partitions]
    labels = np.array([p["is_same"] == "1" for p in pairs])
    calibration = np.array([split_identity(p["image_a"]) == 1 for p in pairs])
    test = ~calibration
    runtime = FaceTransformer(ROOT / "models", OUT / "intel-detector", CHECKPOINT)
    yunet, intel, aligner = runtime.primary, runtime.intel, runtime.aligner
    embedding = runtime.embedding

    if args.timing_only:
        if args.fit_only:
            parser.error("--timing-only uses the test partition")
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True,
                                            max_num_faces=2, min_detection_confidence=.5) as mesh:
            time_and_verify(dataset, pairs, mesh, yunet, intel, aligner, embedding, test)
        return

    suffix = "_fit" if args.fit_only else ""
    baseline_cache = OUT / f"{args.dataset}_face_transformer_vectors{suffix}.npz"
    cache = baseline_cache if not args.center_retry else OUT / (
        f"{args.dataset}_face_transformer_vectors_center_retry{suffix}.npz")
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            vector_sets = {name: dict(zip(data[f"{name}_names"], data[f"{name}_vectors"]))
                           for name in ("mesh", "aligned", "complete")}
    else:
        vector_sets = {route: {} for route in ("mesh", "aligned", "complete")}
        if args.center_retry:
            with np.load(baseline_cache, allow_pickle=False) as data:
                for route in vector_sets:
                    vector_sets[route].update(zip(data[f"{route}_names"], data[f"{route}_vectors"]))
            yunet.setScoreThreshold(.65)
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True,
                                            max_num_faces=2, min_detection_confidence=.5) as mesh:
            names = image_names(pairs)
            if args.center_retry:
                names = [name for name in names if name not in vector_sets["aligned"]]
            for index, name in enumerate(names, 1):
                image = cv2.imread(str(dataset / "raw" / name))
                if image is None:
                    raise OSError(f"Unreadable image: {name}")
                if args.center_retry:
                    image = retry_image(image)
                crop, mesh_scored = align_with_backups(image, mesh, yunet, intel, aligner)
                aligned_scored = crop is not None
                if crop is None:
                    if args.center_retry:
                        continue
                    crop = cv2.resize(center_crop(image), (112, 112))
                vector = embedding(crop)
                if mesh_scored:
                    vector_sets["mesh"][name] = vector
                if aligned_scored:
                    vector_sets["aligned"][name] = vector
                vector_sets["complete"][name] = vector
                if index % 250 == 0:
                    print(f"{args.dataset} FaceTransformer: {index} images", flush=True)
        payload = {}
        for route, vectors in vector_sets.items():
            payload[f"{route}_names"] = np.array(list(vectors))
            payload[f"{route}_vectors"] = np.stack(list(vectors.values()))
        with cache.with_suffix(".tmp").open("wb") as stream:
            np.savez(stream, **payload)
        cache.with_suffix(".tmp").replace(cache)

    if args.fit_only:
        print(f"Saved fit embeddings to {cache.name}", flush=True)
        return

    rows = []
    row_scores = {}
    for route, vectors in vector_sets.items():
        scores = paired_scores(pairs, vectors)
        row_scores[route] = scores
        eligible = calibration & np.isfinite(scores)
        cutoff = threshold(scores[eligible], labels[eligible])
        pred = decision(scores[test], cutoff)
        row = dict(dataset=args.dataset, preprocessing=route, cutoff=cutoff,
                   **metrics(labels[test], pred, scores[test]))
        check_metrics(row, labels[test], pred, scores[test])
        rows.append(row)
        print(route, row["scored"], row["correct_per_attempt"], row["fp"], row["fn"], flush=True)
    aligned, complete = row_scores["aligned"], row_scores["complete"]
    valid = np.isfinite(aligned)
    eligible = calibration & ~valid & np.isfinite(complete)
    aligned_cutoff = next(r["cutoff"] for r in rows if r["preprocessing"] == "aligned")
    # A route without calibration examples from both classes inherits the
    # independently calibrated aligned cutoff. It receives no test feedback.
    has_both_classes = np.unique(labels[eligible]).size == 2
    raw_cutoff = threshold(complete[eligible], labels[eligible]) if has_both_classes else aligned_cutoff
    prediction = np.where(valid, decision(aligned, aligned_cutoff), decision(complete, raw_cutoff))[test]
    row = dict(dataset=args.dataset, preprocessing="separate aligned and raw cutoffs",
               cutoff=aligned_cutoff, **metrics(labels[test], prediction))
    check_metrics(row, labels[test], prediction)
    rows.append(row)
    for result in rows:
        result["raw_cutoff"] = raw_cutoff if result is row else ""
        result["raw_calibration_pairs"] = int(eligible.sum()) if result is row else ""
        result["raw_calibration_impostors"] = int((eligible & ~labels).sum()) if result is row else ""
        result["raw_cutoff_source"] = ("raw_calibration" if has_both_classes else
                                       "shared_aligned_cutoff") if result is row else ""
    print(row["preprocessing"], row["tp"] + row["tn"], row["correct_per_attempt"], row["fp"], row["fn"], flush=True)
    output = f"{args.dataset}_face_transformer_center_retry.csv" if args.center_retry else f"{args.dataset}_face_transformer.csv"
    write_csv(OUT / output, rows)


if __name__ == "__main__":
    main()
