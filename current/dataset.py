import csv
from pathlib import Path


def read_pairs(folder, folds=None):
    with (folder / "pairs.csv").open(encoding="utf-8-sig", newline="") as file:
        pairs = list(csv.DictReader(file))
    pairs = [pair for pair in pairs if folds is None or int(pair["fold_id"]) in folds]
    if not pairs:
        raise ValueError("No pairs found for these folds.")
    return pairs


def image_names(pairs):
    return sorted({pair[key] for pair in pairs for key in ("image_a", "image_b")})


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def image_paths(dataset, output, mode, pairs):
    names = image_names(pairs)
    if mode in ("aligned", "raw"):
        return {name: dataset / mode / name for name in names}

    with (output / "detections.csv").open(newline="", encoding="utf-8") as file:
        statuses = {row["image"]: row["status"] for row in csv.DictReader(file)}
    missing = set(names) - statuses.keys()
    if missing:
        raise ValueError(f"Run prepare_faces.py first for the selected pairs ({len(missing)} missing).")
    return {name: output / "crops" / Path(name).with_suffix(".png")
            for name in names if statuses[name] == "ok"}
