"""Build the Windows local API source ZIP without model weights."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "face-comparison-local-api"
RUNTIME_FILES = (
    "current/local_api.py",
    "current/local_api.html",
    "current/local_api_calibration.json",
    "current/local_api_requirements.txt",
    "current/compare_two_images.py",
    "current/compare_cascade.py",
    "current/recognizers/__init__.py",
    "current/recognizers/adaface.py",
    "current/recognizers/adafaceir101.py",
    "current/recognizers/facenet.py",
    "current/recognizers/inception_resnet_v1.py",
    "current/recognizers/preprocess.py",
    "current/recognizers/FACENET_LICENSE.md",
    "models/comparison/AdaFace/net.py",
    "models/comparison/AdaFace/LICENSE",
)
WINDOWS_FILES = ("README.md", "Setup.cmd", "Start.cmd")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "dist" / f"{PACKAGE_NAME}.zip",
    )
    output = parser.parse_args().output.resolve()
    files = [(ROOT / name, name) for name in RUNTIME_FILES]
    files.extend((ROOT / "current" / "package_windows" / name, name) for name in WINDOWS_FILES)
    for source, _ in files:
        if not source.is_file():
            raise FileNotFoundError(source)

    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for source, name in files:
            archive.write(source, f"{PACKAGE_NAME}/{name}")
    print(output)


if __name__ == "__main__":
    main()
