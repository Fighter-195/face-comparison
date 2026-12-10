import argparse
import csv
from pathlib import Path
from shutil import copyfileobj
from zipfile import ZipFile


def read_index(archive, source):
    index = {}
    for line in archive.read(source).decode().splitlines():
        key, image = line.split()
        index[int(key)] = image.removeprefix("../")
    return index


def prepare_protocol(archive, root, output, protocol, frontal, profile):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    images = {}
    for fold in range(1, 11):
        fold_path = f"{root}/Protocol/Split/{protocol}/{fold:02}"
        for label, filename in ((1, "same.txt"), (0, "diff.txt")):
            lines = archive.read(f"{fold_path}/{filename}").decode().splitlines()
            assert len(lines) == 350
            for line in lines:
                first, second = map(int, line.split(","))
                sources = (frontal[first], (profile if protocol == "FP" else frontal)[second])
                names = []
                people = []
                for source in sources:
                    person, pose, photo = Path(source).parts[-3:]
                    name = f"{person}_{pose}_{photo}"
                    names.append(name)
                    people.append(person)
                    images[name] = source
                assert (people[0] == people[1]) == bool(label)
                rows.append((len(rows), fold, label, *names))

    raw = output / "raw"
    raw.mkdir(exist_ok=True)
    for name, source in images.items():
        with archive.open(f"{root}/{source}") as original, (raw / name).open("wb") as image:
            copyfileobj(original, image)
    with (output / "pairs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("pair_id", "fold_id", "is_same", "image_a", "image_b"))
        writer.writerows(rows)
    print(f"{protocol}: {len(rows)} pairs, {len(images)} original images", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        index_path, = [name for name in archive.namelist()
                       if name.endswith("cfp-dataset/Protocol/Pair_list_F.txt")]
        root = index_path.split("/Protocol/")[0]
        frontal = read_index(archive, index_path)
        profile = read_index(archive, f"{root}/Protocol/Pair_list_P.txt")
        assert len(frontal) == 5000 and len(profile) == 2000
        for protocol in ("FP", "FF"):
            prepare_protocol(archive, root, args.output / protocol, protocol, frontal, profile)


if __name__ == "__main__":
    main()
