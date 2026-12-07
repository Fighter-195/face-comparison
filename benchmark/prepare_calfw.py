import argparse
from pathlib import Path

import pyarrow.parquet as parquet

from dataset import image_names, read_pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--mode", choices=("raw", "aligned"), default="raw")
    args = parser.parse_args()
    needed = set(image_names(read_pairs(args.dataset)))
    output = args.dataset / args.mode
    output.mkdir(exist_ok=True)

    archive = parquet.ParquetFile(args.dataset / f"{args.mode}.parquet")
    for batch in archive.iter_batches(batch_size=64, columns=["image"]):
        for row in batch.to_pylist():
            image = row["image"]
            name = Path(image["path"]).name
            if name in needed:
                (output / name).write_bytes(image["bytes"])
                needed.remove(name)
    if needed:
        raise ValueError(f"{len(needed)} pair images were missing from the archive.")


if __name__ == "__main__":
    main()
