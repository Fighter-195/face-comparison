"""Benchmark an Intel detector and landmark model against YuNet on XQLFW."""

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from compare_two_images import normalize
from face_transformer_runtime import CANDIDATES, IntelAligner
from dataset import image_names, read_pairs, write_csv
from recognizers import sface
from study_embeddings import ROOT
from study_evaluate import cosine_scores, decision, metrics, split_identity, threshold, vectors_and_indices
from study_integrity import check_metrics
from study_preprocessing_ablation import detected, paired_scores

OUT = ROOT / "runs/verification-audit"
MODELS = OUT / "intel-detector"

def main():
    cv2.setNumThreads(2)
    dataset = ROOT / "datasets/XQLFW"
    pairs = [p for p in read_pairs(dataset)
             if split_identity(p["image_a"]) == split_identity(p["image_b"]) in (1, 2)]
    labels = np.array([p["is_same"] == "1" for p in pairs])
    calibration = np.array([split_identity(p["image_a"]) == 1 for p in pairs])
    test = ~calibration
    models = ROOT / "models"
    aligner = cv2.FaceRecognizerSF.create(str(models / "face_recognition_sface_2021dec.onnx"), "")
    intel = IntelAligner(aligner, MODELS)
    embed = sface.load(models)
    vectors, confidence = {}, {}
    for index, name in enumerate(image_names(pairs), 1):
        image = cv2.imread(str(dataset / "raw" / name))
        if image is None:
            raise OSError(f"Unreadable image: {name}")
        proposals = intel.proposals(image)
        if proposals.size:
            crop = intel.align(image, proposals[0])
            if crop is not None:
                confidence[name] = (proposals[0, 2], proposals[1, 2] if len(proposals) > 1 else -1)
                vectors[name] = normalize(embed([crop])[0], "SFace")
        if index % 500 == 0:
            print(f"Intel detector: {index} images processed", flush=True)

    calibrated = []
    for confidence_cutoff in CANDIDATES:
        selected = {name: vector for name, vector in vectors.items()
                    if confidence[name][0] >= confidence_cutoff > confidence[name][1]}
        scores = paired_scores(pairs, selected)
        eligible = calibration & np.isfinite(scores)
        cutoff = threshold(scores[eligible], labels[eligible])
        row = metrics(labels[calibration], decision(scores[calibration], cutoff))
        calibrated.append((row["balanced_correct_per_attempt"], confidence_cutoff, cutoff, scores))
    _, intel_confidence, intel_cutoff, intel_scores = max(calibrated, key=lambda c: (c[0], c[1]))

    yunet_scores = cosine_scores(*vectors_and_indices(OUT / "XQLFW_SFace.npz", pairs))
    eligible = calibration & np.isfinite(yunet_scores)
    yunet_cutoff = threshold(yunet_scores[eligible], labels[eligible])
    conditions = [
        ("YuNet landmarks", .85, yunet_cutoff, yunet_scores),
        ("Intel detector + landmarks", intel_confidence, intel_cutoff, intel_scores),
    ]
    rows = []
    for name, detector_cutoff, cutoff, scores in conditions:
        predictions = decision(scores[test], cutoff)
        row = dict(dataset="XQLFW", preprocessing=name, detector_confidence=detector_cutoff,
                   verification_cutoff=cutoff, **metrics(labels[test], predictions, scores[test]))
        check_metrics(row, labels[test], predictions, scores[test])
        rows.append(row)

    primary = cv2.FaceDetectorYN.create(str(models / "face_detection_yunet_2023mar.onnx"),
                                        "", (320, 320), .85)

    def yunet_crop(image):
        faces = detected(primary, image)
        return aligner.alignCrop(image, faces[0]) if faces is not None and len(faces) == 1 else None

    def intel_crop(image):
        proposals = intel.proposals(image)
        accepted = proposals[proposals[:, 2] >= intel_confidence]
        return intel.align(image, accepted[0]) if len(accepted) == 1 else None

    test_pairs = [p for p, keep in zip(pairs, test) if keep]
    sampled = np.random.default_rng(42).choice(len(test_pairs), 48, replace=False)
    fixtures = [[(dataset / "raw" / test_pairs[i][k]).read_bytes()
                 for k in ("image_a", "image_b")] for i in sampled]

    def process(pair, crop):
        start = perf_counter()
        faces = [crop(cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)) for data in pair]
        scored = all(face is not None for face in faces)
        if scored:
            first, second = (normalize(v, "SFace") for v in embed(faces))
            float(np.dot(first, second))
        return (perf_counter() - start) * 1000, scored

    for row, crop in zip(rows, (yunet_crop, intel_crop)):
        for pair in fixtures[:4]:
            process(pair, crop)
        samples = np.array([process(pair, crop) for pair in fixtures * 2])
        row["timed_requests"] = len(samples)
        row["timed_scored"] = int(samples[:, 1].sum())
        row["wall_p50_ms"] = float(np.median(samples[:, 0]))
        row["wall_p95_ms"] = float(np.percentile(samples[:, 0], 95))
        print(row["preprocessing"], row["scored"], row["correct_per_attempt"], row["fp"],
              row["fn"], row["wall_p95_ms"], flush=True)
    write_csv(OUT / "XQLFW_detector_comparison.csv", rows)


if __name__ == "__main__":
    main()
