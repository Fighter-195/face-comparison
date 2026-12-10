"""Fetch the exact study artifacts from their publishers and verify each digest."""

import argparse
import hashlib
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
OPENCV = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
INTEL = "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1"
HUGGING_FACE = "https://huggingface.co/Martlgap/FaceTransformerOctupletLoss/resolve/602e6e8"
FILES = {
    "FaceTransformerOctupletLoss.onnx": (
        f"{HUGGING_FACE}/FaceTransformerOctupletLoss.onnx",
        "aa995cce8b137ccdc65b394cc57c6b1fdafc7012ce5197e62a4cf8d8e61db4f2",
    ),
    "face_detection_yunet_2023mar.onnx": (
        f"{OPENCV}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "face_recognition_sface_2021dec.onnx": (
        f"{OPENCV}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}
INTEL_CHECKSUMS = {
    "face-detection-retail-0004.xml": "1933e7a49baafaf809c4d4c89d6380f018cccdd3be9f96360bc5de3f3008412fbb262236e06fddb3ecdbb5a6a990d010",
    "face-detection-retail-0004.bin": "a2b4fa6dc07a37fb70d3ff11c207e19c167d45b6db5392e7e759b924df8ce16dbcdb8edff682c38820cc2e54bf6fdabf",
    "landmarks-regression-retail-0009.xml": "f551a3f78308205aee2b921b1127d6a085414bcdd2dbc525c19acf70e88aa84033dc3f97ec16cd363d4cba12a461983c",
    "landmarks-regression-retail-0009.bin": "ea8afdd4f0eec7273b21bd55c439d3255dd476411175675646e75349241ff81e50bf8f30fbced3f9d683bdc32bfa3db2",
}
FILES.update({name: (f"{INTEL}/{Path(name).stem}/FP32/{name}", checksum)
              for name, checksum in INTEL_CHECKSUMS.items()})


def matches(path, checksum):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        algorithm = "sha256" if len(checksum) == 64 else "sha384"
        return hashlib.file_digest(stream, algorithm).hexdigest() == checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE / "models")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for filename, (url, checksum) in FILES.items():
        target = args.directory / filename
        if matches(target, checksum):
            print(f"Verified existing {filename}", flush=True)
            continue
        print(f"Downloading {filename}", flush=True)
        with NamedTemporaryFile(dir=args.directory, suffix=".download", delete=False) as output:
            temporary = Path(output.name)
        try:
            with urlopen(Request(url, headers={"User-Agent": "FaceTransformer-local-setup/1.0"}), timeout=60) as response:
                with temporary.open("wb") as output:
                    shutil.copyfileobj(response, output)
            if not matches(temporary, checksum):
                raise ValueError(f"Publisher download checksum mismatch for {filename}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
