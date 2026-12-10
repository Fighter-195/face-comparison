"""Compare face preprocessing on fixed identity-disjoint XQLFW pairs."""

import argparse
import csv
from pathlib import Path
from time import perf_counter, process_time

import cv2
import numpy as np

from compare_two_images import center_crop, normalize
from dataset import image_names, read_pairs, write_csv
from recognizers import sface
from study_embeddings import ROOT
from study_evaluate import cosine_scores, decision, metrics, split_identity, threshold, vectors_and_indices
from study_integrity import check_metrics


def detected(detector, image):
    detector.setInputSize((image.shape[1], image.shape[0]))
    return detector.detect(image)[1]


def boxes_crop(image, face):
    x, y, width, height = face[:4]
    left, top = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
    right = min(image.shape[1], int(np.ceil(x + width)))
    bottom = min(image.shape[0], int(np.ceil(y + height)))
    return image[top:bottom, left:right]


def paired_scores(pairs, vectors):
    lookup = {name: i for i, name in enumerate(vectors)}
    a, b = (np.array([lookup.get(pair[key], -1) for pair in pairs])
            for key in ("image_a", "image_b"))
    return cosine_scores(np.stack(list(vectors.values())), a, b, (a >= 0) & (b >= 0))


def time_routes(out, dataset, pairs, primary, retry, aligner, embed):
    test_pairs = [p for p in pairs if split_identity(p["image_a"]) == 2]
    sampled = np.random.default_rng(42).choice(len(test_pairs), 48, replace=False)
    fixtures = [[(dataset / "raw" / test_pairs[i][k]).read_bytes()
                 for k in ("image_a", "image_b")] for i in sampled]

    def crop(image, route):
        if route == "Center crop without detection":
            return center_crop(image)
        faces = detected(primary, image)
        if faces is None and route == "Landmark alignment with no-face retry":
            image = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            faces = detected(retry, image)
        if faces is None or len(faces) != 1:
            return None
        if route == "YuNet with box crop only":
            return boxes_crop(image, faces[0])
        return aligner.alignCrop(image, faces[0])

    def process(pair, route):
        start, cpu_start = perf_counter(), process_time()
        images = [cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) for data in pair]
        crops = [crop(image, route) for image in images]
        scored = all(region is not None and region.size for region in crops)
        if scored:
            first, second = (normalize(v, "SFace") for v in embed(crops))
            float(np.dot(first, second))
        return (perf_counter() - start) * 1000, (process_time() - cpu_start) * 1000, scored

    rows = []
    for route in ("YuNet with landmark alignment", "YuNet with box crop only",
                  "Center crop without detection", "Landmark alignment with no-face retry"):
        for pair in fixtures[:4]:
            process(pair, route)
        measurements = np.array([process(pair, route) for pair in fixtures * 2])
        rows.append(dict(dataset=dataset.name, preprocessing=route, requests=len(measurements),
                         scored=int(measurements[:, 2].sum()),
                         processing_p50_ms=float(np.median(measurements[:, 0])),
                         processing_p95_ms=float(np.percentile(measurements[:, 0], 95)),
                         process_cpu_mean_ms=float(measurements[:, 1].mean())))
    write_csv(out / f"{dataset.name}_preprocessing_timing.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/verification-audit")
    parser.add_argument("--dataset", choices=("CALFW", "XQLFW"), default="XQLFW")
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    dataset = ROOT / "datasets" / args.dataset
    pairs = [p for p in read_pairs(dataset)
             if split_identity(p["image_a"]) == split_identity(p["image_b"]) in (1, 2)]
    labels = np.array([p["is_same"] == "1" for p in pairs])
    calibration = np.array([split_identity(p["image_a"]) == 1 for p in pairs])
    model_dir = ROOT / "models"
    cv2.setNumThreads(2)
    weight_path = str(model_dir / "face_detection_yunet_2023mar.onnx")
    primary = cv2.FaceDetectorYN.create(weight_path, "", (320, 320), .85)
    retry = cv2.FaceDetectorYN.create(weight_path, "", (320, 320), .75)
    aligner = cv2.FaceRecognizerSF.create(str(model_dir / "face_recognition_sface_2021dec.onnx"), "")
    embed = sface.load(model_dir)
    if args.timing_only:
        time_routes(args.out, dataset, pairs, primary, retry, aligner, embed)
        return
    cache_path = args.out / f"{args.dataset}_SFace.npz"
    with np.load(cache_path, allow_pickle=False) as cache:
        aligned = dict(zip(cache["names"], cache["embeddings"]))
    prep_path = ROOT / "runs" / f"{args.dataset}-fresh" / "detections.csv"
    with prep_path.open(newline="", encoding="utf-8") as stream:
        statuses = {r["image"]: r["status"] for r in csv.DictReader(stream)}
    box_vectors, raw_vectors = {}, {}
    recovered = aligned.copy()
    for index, name in enumerate(image_names(pairs), start=1):
        image = cv2.imread(str(dataset / "raw" / name))
        if image is None:
            continue
        if statuses[name] == "ok":
            faces = detected(primary, image)
            if faces is None or len(faces) != 1:
                raise ValueError(f"Live detector differs from manifest: {name}")
            region = boxes_crop(image, faces[0])
            if not region.size:
                raise ValueError(f"Empty face box: {name}")
            box_vectors[name] = normalize(embed([region])[0], "SFace")
        elif statuses[name] == "no_face":
            enlarged = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            faces = detected(retry, enlarged)
            if faces is not None and len(faces) == 1:
                crop = aligner.alignCrop(enlarged, faces[0])
                recovered[name] = normalize(embed([crop])[0], "SFace")
        raw_vectors[name] = normalize(embed([center_crop(image)])[0], "SFace")
        if index % 500 == 0:
            print(f"{args.dataset}: {index} images processed", flush=True)

    conditions = {
        "YuNet with landmark alignment": cosine_scores(*vectors_and_indices(cache_path, pairs)),
        "YuNet with box crop only": paired_scores(pairs, box_vectors),
        "Center crop without detection": paired_scores(pairs, raw_vectors),
        "Landmark alignment with no-face retry": paired_scores(pairs, recovered),
    }
    test = ~calibration
    rows = []
    for name, scores in conditions.items():
        mask = calibration & np.isfinite(scores)
        cutoff = threshold(scores[mask], labels[mask])
        decisions = decision(scores[test], cutoff)
        row = dict(dataset=args.dataset, preprocessing=name, cutoff=cutoff,
                   **metrics(labels[test], decisions, scores[test]))
        check_metrics(row, labels[test], decisions, scores[test])
        rows.append(row)
        print(name, row["scored"], row["pairs"], row["correct_per_attempt"], flush=True)
    write_csv(args.out / f"{args.dataset}_preprocessing_ablation.csv", rows)


if __name__ == "__main__":
    main()
