import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys

import cv2

from comparision import compare_faces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image1", type=Path)
    parser.add_argument("image2", type=Path)
    args = parser.parse_args()
    images = [str(path.resolve()) for path in (args.image1, args.image2)]

    os.chdir(Path(__file__).resolve().parent.parent)
    if any(cv2.imread(path) is None for path in images):
        print(json.dumps({"verdict": "unreadable_image", "score": None, "pair": None}))
        return

    with redirect_stdout(sys.stderr):
        result = compare_faces(*images)

    if result is None:
        verdict, score, pair = "no_face_detected", None, None
    else:
        score, pair = result
        verdict = "potential_match" if pair is not None else "no_match"
    print(json.dumps({"verdict": verdict, "score": score, "pair": pair}))


if __name__ == "__main__":
    main()
