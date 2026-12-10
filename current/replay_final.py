"""Independently replay FaceTransformer calibration and testing from scalar scores."""

import csv
from pathlib import Path


AUDIT = Path(__file__).resolve().parents[1] / "runs/verification-audit"


def cutoff(rows):
    genuine = sorted(float(row["cosine"]) for row in rows if row["is_same"] == "1")
    impostors = sorted(float(row["cosine"]) for row in rows if row["is_same"] == "0")
    if not genuine or not impostors:
        return None
    from bisect import bisect_left

    def utility(value):
        return ((len(genuine) - bisect_left(genuine, value)) / len(genuine)
                - (len(impostors) - bisect_left(impostors, value)) / len(impostors))

    return max([float("inf"), *genuine, *impostors], key=lambda value: (utility(value), value))


def replay(dataset):
    with (AUDIT / f"{dataset}_final_pair_scores.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with (AUDIT / f"{dataset}_face_transformer_verified.csv").open(newline="", encoding="utf-8") as stream:
        expected = {row["route"]: row for row in csv.DictReader(stream)}
    if any(row["partition"] not in {"calibration", "test"} or row["is_same"] not in {"0", "1"}
           or row["route"] not in {"aligned", "raw_fallback"}
           or not -1 <= float(row["cosine"]) <= 1 for row in rows):
        raise ValueError(f"{dataset}: invalid evidence")
    calibration = [row for row in rows if row["partition"] == "calibration"]
    aligned = cutoff([row for row in calibration if row["route"] == "aligned"])
    raw = cutoff([row for row in calibration if row["route"] == "raw_fallback"])
    thresholds = {"aligned": aligned, "raw_fallback": aligned if raw is None else raw}
    if (aligned, thresholds["raw_fallback"]) != tuple(
        float(expected["total"][key]) for key in ("aligned_cutoff", "raw_cutoff")
    ):
        raise ValueError(f"{dataset}: cutoff replay differs")
    by_route = {route: dict.fromkeys(("tp", "tn", "fp", "fn"), 0) for route in thresholds}
    for row in rows:
        if row["partition"] == "test":
            route = row["route"]
            accept = float(row["cosine"]) >= thresholds[route]
            genuine = row["is_same"] == "1"
            by_route[route][("t" if accept == genuine else "f") + ("p" if accept else "n")] += 1
    by_route["total"] = {key: sum(route[key] for route in by_route.values()) for key in by_route["aligned"]}
    for route, result in by_route.items():
        if result != {key: int(expected[route][key]) for key in result}:
            raise ValueError(f"{dataset}: {route} confusion counts differ")
    result = by_route["total"]
    correct = result["tp"] + result["tn"]
    total = sum(result.values())
    print(f"{dataset}: {correct}/{total} ({correct / total:.2%}); "
          f'{result["fp"]} false matches, {result["fn"]} missed matches')
    return thresholds, result


if __name__ == "__main__":
    for dataset in ("CALFW", "XQLFW"):
        replay(dataset)
