import argparse
from pathlib import Path

import cv2
import h5py


def overlap(box, label):
    x1, y1, x2, y2 = box
    a1, b1, a2, b2 = label
    width = max(0, min(x2, a2) - max(x1, a1))
    height = max(0, min(y2, b2) - max(y1, b1))
    shared = width * height
    union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - shared
    return shared / union


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cutoffs", nargs="*", type=float, default=[0.70, 0.75, 0.80, 0.85, 0.90, 0.95])
    args = parser.parse_args()
    if any(not 0 <= cutoff <= 1 for cutoff in args.cutoffs):
        parser.error("YuNet confidence cutoffs must be between 0 and 1.")

    project = Path(__file__).resolve().parent.parent
    images = project / "testimages"
    model = project / "models" / "face_detection_yunet_2023mar.onnx"
    cv2.setNumThreads(2)
    totals = {cutoff: [0, 0, 0] for cutoff in args.cutoffs}
    labeled = 0
    with h5py.File(images / "anno.mat") as source:
        entries = source["anno"][()].T
        for name_ref, boxes_ref, *_ in entries:
            name = "".join(chr(code) for code in source[name_ref][()].flat)
            labels = []
            for ref in source[boxes_ref][()].flat:
                ((x1, x2), (y1, y2)) = source[ref][()]
                labels.append((x1, y1, x2, y2))
            labeled += len(labels)

            image = cv2.imread(str(images / name))
            height, width = image.shape[:2]
            detector = cv2.FaceDetectorYN.create(str(model), "", (width, height))
            detector.setScoreThreshold(min(args.cutoffs))
            _, found = detector.detect(image)
            faces = [] if found is None else sorted(found, key=lambda face: face[-1], reverse=True)

            for cutoff in args.cutoffs:
                predicted = [face for face in faces if face[-1] >= cutoff]
                used = set()
                for x, y, w, h, *_ in predicted:
                    best_overlap, best_index = 0.0, None
                    for index, label in enumerate(labels):
                        score = overlap((x, y, x + w, y + h), label)
                        if index not in used and score > best_overlap:
                            best_overlap, best_index = score, index
                    if best_overlap >= 0.5:
                        used.add(best_index)
                totals[cutoff][0] += len(used)
                totals[cutoff][1] += len(predicted)
                totals[cutoff][2] += len(predicted) == len(labels)

    for cutoff, (matched, predicted, exact) in totals.items():
        print(f"{cutoff:.2f}: found {matched}/{labeled} labels, "
              f"{matched}/{predicted} boxes matched, {exact}/{len(entries)} exact counts")


if __name__ == "__main__":
    main()
