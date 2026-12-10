import argparse
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
import io
import os
import time

import cv2

from comparision import compare_faces
from compare_faces_vectorized import compare_faces_vectorized


def filename(person, number):
    return f"{person}_{int(number):04d}.jpg"


def read_pairs(labels):
    lines = labels.read_text(encoding="utf-8").splitlines()[1:]
    for line in lines:
        fields = line.split()
        if len(fields) == 3:
            person, first, second = fields
            yield filename(person, first), filename(person, second), True
        elif fields:
            person1, first, person2, second = fields
            yield filename(person1, first), filename(person2, second), False


def image_path(images, name):
    flat_path = images / name
    nested_path = images / name.rsplit("_", 1)[0] / name
    return flat_path if flat_path.is_file() else nested_path


def verdict(result):
    if result is None:
        return "undecided"
    return "match" if result[1] is not None else "different"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("labels", type=Path)
    parser.add_argument("images", type=Path, help="Directory of labeled LFW JPGs")
    parser.add_argument("--method", choices=["baseline", "vectorized"], default="baseline")
    args = parser.parse_args()
    labels, images = args.labels.resolve(), args.images.resolve()
    os.chdir(Path(__file__).resolve().parent.parent)
    cv2.setNumThreads(2)
    compare = compare_faces if args.method == "baseline" else compare_faces_vectorized
    counts = Counter()
    start = time.monotonic()
    for first, second, same_person in read_pairs(labels):
        first, second = image_path(images, first), image_path(images, second)
        if not first.is_file() or not second.is_file():
            raise FileNotFoundError(f"Missing benchmark image in {first}, {second}")
        expected = "match" if same_person else "different"
        with redirect_stdout(io.StringIO()):
            actual = verdict(compare(str(first), str(second)))
        counts[expected, actual] += 1

    total = sum(counts.values())
    correct = counts["match", "match"] + counts["different", "different"]
    print(f"{args.method}: {correct}/{total} correct ({correct / total:.1%})")
    for expected in ("match", "different"):
        print(expected, {actual: counts[expected, actual]
                         for actual in ("match", "different", "undecided")})
    print(f"Elapsed: {time.monotonic() - start:.1f} seconds")


if __name__ == "__main__":
    main()
