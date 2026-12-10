"""Import the official XQLFW protocol and archive into the local dataset layout."""

from pathlib import Path
from zipfile import ZipFile

from dataset import image_names, write_csv


ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT / "datasets" / "XQLFW"
    header, *lines = (folder / "xqlfw_pairs.txt").read_text().splitlines()
    folds, per_class = map(int, header.split())
    if len(lines) != folds * 2 * per_class:
        raise ValueError("Unexpected XQLFW pair count")

    rows = []
    for index, line in enumerate(lines):
        fields = line.split()
        fold, position = divmod(index, 2 * per_class)
        same = position < per_class
        if len(fields) != (3 if same else 4):
            raise ValueError(f"Unexpected pair format at row {index}")
        first, a, *rest = fields
        second, b = (first, rest[0]) if same else rest
        if same != (first == second):
            raise ValueError(f"Unexpected identity labels at row {index}")
        rows.append(dict(pair_id=index, fold_id=fold+1, fold_position=position,
                         is_same=int(same), image_a=f"{first}_{int(a):04}.jpg",
                         image_b=f"{second}_{int(b):04}.jpg"))

    raw = folder / "raw"
    raw.mkdir(exist_ok=True)
    names = image_names(rows)
    with ZipFile(folder / "xqlfw.zip") as archive:
        members = {member.rsplit("/", 1)[-1]: member for member in archive.namelist()
                   if member.lower().endswith(".jpg")}
        for name in names:
            (raw / name).write_bytes(archive.read(members[name]))
    write_csv(folder / "pairs.csv", rows)
    print(f"XQLFW: {len(rows)} pairs, {len(names)} referenced images, {folds} folds", flush=True)


if __name__ == "__main__":
    main()
