import argparse
import importlib
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from compare_cascade import choose_threshold, read_scores


ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = Path(os.environ.get("FACE_COMPARE_MODEL_DIR", ROOT / "models")).resolve()
DEFAULT_CALIBRATION = ROOT / "runs" / "CALFW-ir101-edgeface-fallback-cuda"
_DETAILS_CACHE = None
_CALIBRATION_CACHE = {}
_EMBEDDER_CACHE = {}
_OPENCV_CACHE = None
MODELS = {
    "AdaFaceIR101": {
        "module": "adafaceir101",
        "weights": MODEL_ROOT / "comparison" / "AdaFace-IR101-WebFace4M.safetensors",
        "architecture": "AdaFace IR-101, WebFace4M checkpoint",
        "parameters": 65150912,
        "input": "112x112 BGR",
    },
    "FaceNet": {
        "module": "facenet",
        "weights": MODEL_ROOT / "comparison" / "20180402-114759-vggface2.pt",
        "architecture": "InceptionResnetV1, VGGFace2 checkpoint",
        "parameters": 23482624,
        "input": "160x160 RGB",
    },
    "YuNet": {
        "weights": MODEL_ROOT / "face_detection_yunet_2023mar.onnx",
        "architecture": "OpenCV FaceDetectorYN, March 2023",
        "parameters": None,
    },
    "SFace aligner": {
        "weights": MODEL_ROOT / "face_recognition_sface_2021dec.onnx",
        "architecture": "OpenCV FaceRecognizerSF alignCrop",
        "parameters": None,
    },
}


def model_details():
    global _DETAILS_CACHE
    if _DETAILS_CACHE is not None:
        return _DETAILS_CACHE, 0.0, False
    details = {}
    started = perf_counter()
    missing = [spec["weights"] for spec in MODELS.values() if not spec["weights"].is_file()]
    if missing:
        paths = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing model weights:\n{paths}")
    for name, spec in MODELS.items():
        path = spec["weights"]
        details[name] = {
            "architecture": spec["architecture"],
            "weights": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            "file_bytes": path.stat().st_size,
            "file_mib": round(path.stat().st_size / (1024 * 1024), 2),
            "parameter_count": spec["parameters"],
        }
        if "input" in spec:
            details[name]["input"] = spec["input"]
            details[name]["embedding_dimension"] = 512
    _DETAILS_CACHE = details
    return details, perf_counter() - started, True


def calibration_cutoffs(folder):
    key = str(folder.resolve())
    if key in _CALIBRATION_CACHE:
        return _CALIBRATION_CACHE[key], 0.0, False
    started = perf_counter()
    if folder.suffix == ".json":
        with folder.open(encoding="utf-8") as file:
            result = json.load(file)
        for name in ("AdaFaceIR101", "FaceNet"):
            cutoff = result[name]
            if not isinstance(cutoff, (int, float)) or not -1 <= cutoff <= 1:
                raise ValueError(f"Invalid {name} cutoff in {folder}.")
        _CALIBRATION_CACHE[key] = result
        return result, perf_counter() - started, True

    _, labels, detected, pairs = read_scores(folder)
    _, _, raw, _ = read_scores(folder, "raw", expected_pairs=pairs)
    if "AdaFaceIR101" not in detected or "FaceNet" not in raw:
        raise ValueError(
            f"{folder} needs detected_AdaFaceIR101.csv and raw_FaceNet.csv."
        )

    adaface = detected["AdaFaceIR101"]
    usable = np.isfinite(adaface)
    if not usable.any():
        raise ValueError("Calibration results contain no usable detected-face scores.")

    adaface_cutoff = choose_threshold(adaface[usable], labels[usable])
    facenet_scores = raw["FaceNet"]
    raw_usable = np.isfinite(facenet_scores)
    if not raw_usable.any():
        raise ValueError("Calibration results contain no usable FaceNet scores.")
    result = {
        "AdaFaceIR101": adaface_cutoff,
        "FaceNet": choose_threshold(facenet_scores[raw_usable], labels[raw_usable]),
        "calibration_pairs": len(pairs),
        "calibration_folder": str(folder),
    }
    _CALIBRATION_CACHE[key] = result
    return result, perf_counter() - started, True


def normalize(feature, name):
    vector = np.asarray(feature, dtype=np.float32).reshape(-1)
    length = float(np.linalg.norm(vector))
    if not np.isfinite(length) or length <= 0:
        raise ValueError(f"{name} returned an invalid embedding.")
    return vector / length


def score_images(embed, image_a, image_b, name, device):
    if device == "cuda":
        torch.cuda.synchronize()
    started = perf_counter()
    features = embed([image_a, image_b])
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = perf_counter() - started
    if len(features) != 2:
        raise ValueError(f"{name} did not return two embeddings.")
    first, second = (normalize(feature, name) for feature in features)
    return float(np.clip(np.dot(first, second), -1.0, 1.0)), elapsed


def center_crop(image):
    height, width = image.shape[:2]
    size = min(height, width)
    top, left = (height - size) // 2, (width - size) // 2
    return image[top:top + size, left:left + size]


def detect_and_align(image, detector, aligner):
    height, width = image.shape[:2]
    detector.setInputSize((width, height))
    started = perf_counter()
    _, faces = detector.detect(image)
    detection_seconds = perf_counter() - started
    faces = [] if faces is None else faces
    info = {
        "status": "ok" if len(faces) == 1 else ("no_face" if len(faces) == 0 else "multiple_faces"),
        "image_size_wh": [width, height],
        "faces": [
            {
                "box_xywh": [float(value) for value in face[:4]],
                "confidence": float(face[-1]),
            }
            for face in faces
        ],
        "detection_seconds": detection_seconds,
        "alignment_seconds": 0.0,
    }
    if len(faces) != 1:
        return None, info

    started = perf_counter()
    crop = aligner.alignCrop(image, faces[0])
    info["alignment_seconds"] = perf_counter() - started
    if crop is None:
        raise RuntimeError("SFace could not align the detected face.")
    return crop, info


def load_embedder(name, device):
    key = (name, device)
    if key in _EMBEDDER_CACHE:
        return _EMBEDDER_CACHE[key], 0.0, False
    started = perf_counter()
    adapter = importlib.import_module(f"recognizers.{MODELS[name]['module']}")
    embed = adapter.load(MODEL_ROOT, device=device)
    _EMBEDDER_CACHE[key] = embed
    return embed, perf_counter() - started, True


def load_opencv_models():
    global _OPENCV_CACHE
    if _OPENCV_CACHE is not None:
        return _OPENCV_CACHE, {"YuNet": 0.0, "SFace aligner": 0.0}, False
    started = perf_counter()
    detector_started = perf_counter()
    detector = cv2.FaceDetectorYN.create(str(MODELS["YuNet"]["weights"]), "", (320, 320), 0.85)
    detector_seconds = perf_counter() - detector_started
    aligner_started = perf_counter()
    aligner = cv2.FaceRecognizerSF.create(str(MODELS["SFace aligner"]["weights"]), "")
    aligner_seconds = perf_counter() - aligner_started
    _OPENCV_CACHE = (detector, aligner)
    return _OPENCV_CACHE, {
        "YuNet": detector_seconds,
        "SFace aligner": aligner_seconds,
        "total": perf_counter() - started,
    }, True


def preload_models(device, calibration_folder):
    started = perf_counter()
    calibration, calibration_seconds, calibration_loaded = calibration_cutoffs(calibration_folder)
    details, details_seconds, details_loaded = model_details()
    _, opencv_loads, opencv_loaded = load_opencv_models()
    load_times = {name: opencv_loads[name] for name in ("YuNet", "SFace aligner")}
    warmup_times = {}
    dummy = np.zeros((112, 112, 3), dtype=np.uint8)
    for name in ("AdaFaceIR101", "FaceNet"):
        embed, elapsed, _ = load_embedder(name, device)
        load_times[name] = elapsed
        if device == "cuda":
            torch.cuda.synchronize()
        warm_started = perf_counter()
        embed([dummy, dummy])
        if device == "cuda":
            torch.cuda.synchronize()
        warmup_times[name] = perf_counter() - warm_started

    detector, _ = _OPENCV_CACHE
    detector.setInputSize((320, 320))
    warm_started = perf_counter()
    detector.detect(np.zeros((320, 320, 3), dtype=np.uint8))
    warmup_times["YuNet"] = perf_counter() - warm_started
    return {
        "device": device,
        "model_load_ms_by_model": {
            name: round(seconds * 1000.0, 3) for name, seconds in load_times.items()
        },
        "warmup_ms_by_model": {
            name: round(seconds * 1000.0, 3) for name, seconds in warmup_times.items()
        },
        "calibration_load_ms": round(calibration_seconds * 1000.0, 3),
        "model_metadata_scan_ms": round(details_seconds * 1000.0, 3),
        "preload_total_ms": round((perf_counter() - started) * 1000.0, 3),
        "cache_status": {
            "calibration": "loaded" if calibration_loaded else "cached",
            "model_metadata": "loaded" if details_loaded else "cached",
            "YuNet and SFace aligner": "loaded" if opencv_loaded else "cached",
        },
        "model_details": details,
        "calibration_pairs": calibration["calibration_pairs"],
    }


def _compare_loaded_images(
    image_a,
    image_b,
    image_a_name,
    image_b_name,
    device,
    cutoffs,
    calibration_seconds,
    details,
    details_seconds,
    image_seconds,
    total_started,
):
    model_load_seconds = {}
    recognition_seconds = {}
    (detector, aligner), opencv_loads, _ = load_opencv_models()

    crop_a, detection_a = detect_and_align(image_a, detector, aligner)
    crop_b, detection_b = detect_and_align(image_b, detector, aligner)
    scores = {"AdaFaceIR101": None, "FaceNet": None}

    if crop_a is not None and crop_b is not None:
        adaface, elapsed, _ = load_embedder("AdaFaceIR101", device)
        model_load_seconds["AdaFaceIR101"] = elapsed
        scores["AdaFaceIR101"], recognition_seconds["AdaFaceIR101"] = score_images(
            adaface, crop_a, crop_b, "AdaFaceIR101", device
        )
        selected_model = "AdaFaceIR101"
        selected_score = scores["AdaFaceIR101"]
        cutoff = cutoffs["AdaFaceIR101"]
    else:
        facenet, elapsed, _ = load_embedder("FaceNet", device)
        model_load_seconds["FaceNet"] = elapsed
        scores["FaceNet"], recognition_seconds["FaceNet"] = score_images(
            facenet,
            center_crop(image_a),
            center_crop(image_b),
            "FaceNet",
            device,
        )
        selected_model = "FaceNet raw-image fallback"
        selected_score = scores["FaceNet"]
        cutoff = cutoffs["FaceNet"]

    timings_seconds = {
        "calibration_read": calibration_seconds,
        "model_metadata_scan": details_seconds,
        "image_read": image_seconds,
        "model_load_by_model": model_load_seconds,
        "yunet_load": opencv_loads["YuNet"],
        "sface_aligner_load": opencv_loads["SFace aligner"],
        "yunet_detection": detection_a["detection_seconds"] + detection_b["detection_seconds"],
        "sface_alignment": detection_a["alignment_seconds"] + detection_b["alignment_seconds"],
        "recognition_by_model": recognition_seconds,
        "end_to_end": perf_counter() - total_started,
    }
    timings_ms = {
        key: (
            {name: round(seconds * 1000.0, 3) for name, seconds in values.items()}
            if isinstance(values, dict)
            else round(values * 1000.0, 3)
        )
        for key, values in timings_seconds.items()
    }
    return {
        "image_a": str(image_a_name),
        "image_b": str(image_b_name),
        "decision": "SAME_PERSON" if selected_score >= cutoff else "DIFFERENT_PERSON",
        "decision_model": selected_model,
        "similarity_score": selected_score,
        "decision_cutoff": cutoff,
        "scores": scores,
        "detection": {"image_a": detection_a, "image_b": detection_b},
        "calibration": cutoffs,
        "model_details": details,
        "timings_seconds": timings_seconds,
        "timings_ms": timings_ms,
        "end_to_end_ms": timings_ms["end_to_end"],
        "device": device,
    }


def run(image_a_path, image_b_path, device, calibration_folder):
    total_started = perf_counter()
    cutoffs, calibration_seconds, _ = calibration_cutoffs(calibration_folder)
    details, details_seconds, _ = model_details()

    image_started = perf_counter()
    image_a = cv2.imread(str(image_a_path))
    image_b = cv2.imread(str(image_b_path))
    if image_a is None:
        raise OSError(f"Could not read image: {image_a_path}")
    if image_b is None:
        raise OSError(f"Could not read image: {image_b_path}")
    image_seconds = perf_counter() - image_started
    return _compare_loaded_images(
        image_a,
        image_b,
        image_a_path,
        image_b_path,
        device,
        cutoffs,
        calibration_seconds,
        details,
        details_seconds,
        image_seconds,
        total_started,
    )


def run_images(image_a, image_b, device, calibration_folder):
    for name, image in (("image_a", image_a), ("image_b", image_b)):
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.size == 0
        ):
            raise ValueError(f"{name} must be a non-empty BGR image with three channels.")

    total_started = perf_counter()
    cutoffs, calibration_seconds, _ = calibration_cutoffs(calibration_folder)
    details, details_seconds, _ = model_details()
    return _compare_loaded_images(
        image_a,
        image_b,
        "uploaded image A",
        "uploaded image B",
        device,
        cutoffs,
        calibration_seconds,
        details,
        details_seconds,
        0.0,
        total_started,
    )


def format_result(result):
    lines = [
        f"Result: {result['decision']}",
        f"Decision model: {result['decision_model']}",
        f"Similarity score: {result['similarity_score']:.6f}",
        "Similarity scores by model:",
    ]
    for name, score in result["scores"].items():
        lines.append(f"  {name}: {'not run' if score is None else f'{score:.6f}'}")
    lines.append(f"Decision cutoff: {result['decision_cutoff']:.6f}")
    lines.append(f"Time taken (end-to-end): {result['end_to_end_ms']:.3f} ms")

    timings = result["timings_ms"]
    model_loads = timings["model_load_by_model"]
    if model_loads:
        loads = ", ".join(f"{name} {elapsed:.3f} ms" for name, elapsed in model_loads.items())
        lines.append(f"Model load: {loads}")
    inference = timings["recognition_by_model"]
    if inference:
        runs = ", ".join(f"{name} {elapsed:.3f} ms" for name, elapsed in inference.items())
        lines.append(f"Inference: {runs}")
    lines.append(
        "Detection: "
        f"{timings['yunet_detection']:.3f} ms; alignment: "
        f"{timings['sface_alignment']:.3f} ms"
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare image pairs using YuNet, AdaFaceIR101 and FaceNet fallback. "
            "Run without image paths to preload once and compare pairs interactively."
        )
    )
    parser.add_argument("image_a", type=Path, nargs="?")
    parser.add_argument("image_b", type=Path, nargs="?")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    args = parser.parse_args()
    if (args.image_a is None) != (args.image_b is None):
        parser.error("Provide both image paths, or provide neither for interactive mode.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment.")
    if args.image_a is not None and not args.image_a.is_file():
        parser.error(f"Image does not exist: {args.image_a}")
    if args.image_b is not None and not args.image_b.is_file():
        parser.error(f"Image does not exist: {args.image_b}")

    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    try:
        if not args.calibration.is_dir():
            raise FileNotFoundError(f"Calibration folder does not exist: {args.calibration}")
        if args.image_a is not None:
            result = run(
                args.image_a.resolve(),
                args.image_b.resolve(),
                args.device,
                args.calibration.resolve(),
            )
            print(format_result(result))
            return

        preload = preload_models(args.device, args.calibration.resolve())
        print("PRELOAD SUMMARY")
        print(json.dumps(preload, indent=2, allow_nan=False))
        print("\nInteractive comparison is ready. Enter q at either prompt to quit.")
        while True:
            image_a = input("\nImage A path (or q to quit): ").strip().strip('"')
            if image_a.lower() == "q":
                break
            image_b = input("Image B path (or q to quit): ").strip().strip('"')
            if image_b.lower() == "q":
                break
            try:
                result = run(
                    Path(image_a).expanduser().resolve(),
                    Path(image_b).expanduser().resolve(),
                    args.device,
                    args.calibration.resolve(),
                )
                print(format_result(result))
            except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
                print(f"Error: {error}")
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
