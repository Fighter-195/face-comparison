import argparse
from contextlib import redirect_stdout
import io
import math
import os
from pathlib import Path
import random

import cv2

from comparision import compare_faces
from compare_faces_conservative import choose_pair
from compare_faces_vectorized import similarity_matrix
from test_matching import image_path, read_pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("labels", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("--method", choices=["baseline", "vectorized", "conservative"],
                        default="baseline")
    parser.add_argument("--cutoffs", nargs="+", type=float,
                        default=[0.20, 0.25, 0.30, 0.35, 0.363, 0.40, 0.45])
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--limit-per-class", type=int)
    args = parser.parse_args()

    if any(not math.isfinite(cutoff) or not -1 <= cutoff <= 1 for cutoff in args.cutoffs):
        parser.error("Cosine cutoffs must be between -1 and 1.")
    if not math.isfinite(args.margin) or args.margin < 0:
        parser.error("The margin must be a nonnegative number.")
    if args.limit_per_class is not None and args.limit_per_class < 1:
        parser.error("--limit-per-class must be positive.")

    images = args.images.resolve()
    pairs = list(read_pairs(args.labels))
    if args.limit_per_class is not None:
        random.Random(42).shuffle(pairs)
        same = [row for row in pairs if row[2]]
        different = [row for row in pairs if not row[2]]
        pairs = same[:args.limit_per_class] + different[:args.limit_per_class]
    if not pairs:
        parser.error("There are no labeled pairs to test.")

    os.chdir(Path(__file__).resolve().parent.parent)
    cv2.setNumThreads(2)
    results = []
    for index, (first, second, expected_match) in enumerate(pairs, start=1):
        path1 = image_path(images, first)
        path2 = image_path(images, second)
        if not path1.is_file() or not path2.is_file():
            raise FileNotFoundError(f"Missing benchmark image: {path1} or {path2}")

        scores = None
        with redirect_stdout(io.StringIO()):
            if args.method == "baseline":
                result = compare_faces(str(path1), str(path2))
                best = None if result is None else result[0]
            else:
                scores = similarity_matrix(str(path1), str(path2))
                best = None if scores is None else float(scores.max())
        results.append((expected_match, best, scores))

        if index % 100 == 0:
            print(f"Scored {index}/{len(pairs)} pairs", flush=True)

    print(f"Method: {args.method} | Labeled pairs: {len(results)}")
    print("cutoff  correct  accuracy  false matches  missed matches  no decision")
    for cutoff in args.cutoffs:
        correct = false_matches = missed = undecided = 0
        for expected_match, best, scores in results:
            if best is None:
                undecided += 1
                continue
            if args.method == "conservative":
                verdict, _, _ = choose_pair(scores, threshold=cutoff, margin=args.margin)
                if verdict == "ambiguous":
                    undecided += 1
                    continue
                predicted_match = verdict == "potential_match"
            else:
                predicted_match = best >= cutoff

            if predicted_match == expected_match:
                correct += 1
            elif predicted_match:
                false_matches += 1
            else:
                missed += 1

        print(f"{cutoff:6.3f}  {correct:7d}  {correct / len(results):8.1%}"
              f"  {false_matches:13d}  {missed:14d}  {undecided:11d}")


if __name__ == "__main__":
    main()
