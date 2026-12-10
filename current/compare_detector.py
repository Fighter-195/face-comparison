import argparse
import csv
from pathlib import Path

import numpy as np

from compare_cascade import PAIR_KEYS, choose_threshold, write_csv


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    keys = [tuple(row[key] for key in PAIR_KEYS) for row in rows]
    scores = np.array([float(row["score"]) if row["score"] else np.nan for row in rows])
    return keys, scores


def evaluate(values, folds, same, usable):
    accepted = np.zeros(len(same), dtype=bool)
    for fold in np.unique(folds):
        train = usable & (folds != fold)
        test = usable & (folds == fold)
        cutoff = choose_threshold(values[train], same[train])
        accepted[test] = values[test] >= cutoff
    fp = int((usable & ~same & accepted).sum())
    fn = int((usable & same & ~accepted).sum())
    correct = int(usable.sum()) - fp - fn
    return accepted, correct, fp, fn


def compare(root, exclude):
    results = []
    for protocol in sorted(path for path in root.iterdir() if path.is_dir()):
        if protocol.name in exclude:
            continue
        for without_path in sorted((*protocol.glob("raw_*.csv"), *protocol.glob("aligned_*.csv"))):
            condition, model = without_path.stem.split("_", 1)
            with_path = protocol / f"detected_{model}.csv"
            if not with_path.is_file():
                continue
            pairs, detected = read(with_path)
            other_pairs, without = read(without_path)
            if pairs != other_pairs:
                raise ValueError(f"Pair list differs for {protocol.name} {model}")
            folds = np.array([int(pair[1]) for pair in pairs])
            same = np.array([pair[2] == "1" for pair in pairs])
            detected_ok, without_ok = np.isfinite(detected), np.isfinite(without)
            common = detected_ok & without_ok
            if not common.any():
                continue
            first, correct_first, fp_first, fn_first = evaluate(detected, folds, same, detected_ok)
            second, correct_second, fp_second, fn_second = evaluate(without, folds, same, without_ok)
            _, common_first, _, _ = evaluate(detected, folds, same, common)
            _, common_second, _, _ = evaluate(without, folds, same, common)
            recovered = without_ok & ~detected_ok
            fallback_correct = int((recovered & (second == same)).sum())
            results.append({
                "protocol": protocol.name, "model": model, "no_detector_input": condition,
                "pairs": len(pairs), "detected_scored": int(detected_ok.sum()),
                "without_scored": int(without_ok.sum()), "common_scored": int(common.sum()),
                "detected_accuracy_all": correct_first / len(pairs),
                "without_accuracy_all": correct_second / len(pairs),
                "detected_accuracy_common": common_first / int(common.sum()),
                "without_accuracy_common": common_second / int(common.sum()),
                "detected_false_matches": fp_first, "without_false_matches": fp_second,
                "detected_missed_matches": fn_first, "without_missed_matches": fn_second,
                "only_without_scored": int(recovered.sum()),
                "only_without_correct": fallback_correct,
                "detected_then_fallback_accuracy_all": (correct_first + fallback_correct) / len(pairs),
                "fallback_false_matches_added": int((recovered & ~same & second).sum()),
                "fallback_missed_matches_added": int((recovered & same & ~second).sum()),
                "only_detected_scored": int((detected_ok & ~without_ok).sum()),
                "only_detected_correct": int((detected_ok & ~without_ok & (first == same)).sum()),
            })
    if not results:
        raise ValueError("No matching detector-on and detector-off scores")
    write_csv(root / "detector-ablation.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--exclude", nargs="+", default=[])
    args = parser.parse_args()
    compare(args.results, args.exclude)
