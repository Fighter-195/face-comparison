import argparse
from collections import Counter
from pathlib import Path

import cv2

from dataset import image_names, read_pairs, write_csv


def main():
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=project_root)
    parser.add_argument("--dataset", type=Path, default=project_root / "datasets" / "CALFW")
    parser.add_argument("--out", type=Path, default=project_root / "runs" / "CALFW-fresh")
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--cutoff", type=float, default=0.85)
    args = parser.parse_args()

    cv2.setNumThreads(2)
    models = args.project / "models"
    detector = cv2.FaceDetectorYN.create(
        str(models / "face_detection_yunet_2023mar.onnx"), "", (320, 320), args.cutoff
    )
    aligner = cv2.FaceRecognizerSF.create(
        str(models / "face_recognition_sface_2021dec.onnx"), ""
    )
    names = image_names(read_pairs(args.dataset, args.folds))
    crops = args.out / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    rows = []
    counts = Counter()

    for index, name in enumerate(names, 1):
        image = cv2.imread(str(args.dataset / "raw" / name))
        status, count = "unreadable", None
        if image is not None:
            height, width = image.shape[:2]
            detector.setInputSize((width, height))
            _, faces = detector.detect(image)
            count = 0 if faces is None else len(faces)
            status = {0: "no_face", 1: "ok"}.get(count, "multiple_faces")
            if count == 1:
                crop = aligner.alignCrop(image, faces[0])
                if not cv2.imwrite(str(crops / Path(name).with_suffix(".png")), crop):
                    raise OSError(f"Could not save crop for {name}")
        rows.append({"image": name, "faces": count, "status": status,
                     "confidence_cutoff": args.cutoff})
        counts[status] += 1
        if index % 1000 == 0:
            print(f"Detected faces in {index}/{len(names)} images", flush=True)

    write_csv(args.out / "detections.csv", rows)
    print(dict(counts), flush=True)


if __name__ == "__main__":
    main()
