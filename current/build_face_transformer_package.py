"""Build the standalone FaceTransformer Windows package without model binaries."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
NAME = "face-transformer-local-api"
FILES = ("README.md", "Setup.cmd", "Start.cmd", "requirements.txt", "server.py", "index.html", "fetch_models.py")


def main():
    output = ROOT / "dist" / f"{NAME}.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    files = [*(ROOT / "local_api" / filename for filename in FILES),
             ROOT / "current/face_transformer_runtime.py"]
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        for file in files:
            entry = ZipInfo(f"{NAME}/{file.name}")
            entry.compress_type = ZIP_DEFLATED
            archive.writestr(entry, file.read_bytes())
    temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
