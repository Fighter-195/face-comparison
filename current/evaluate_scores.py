import argparse
import csv
from pathlib import Path

import numpy as np

from dataset import write_csv


def choose_cutoff(scores, same):
    order = np.argsort(-scores)
    scores, same = scores[order], same[order]
    group_ends = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    correct = np.cumsum(np.where(same, 1, -1))[group_ends]
    if correct.max() <= 0:
        return float(np.nextafter(scores[0], np.inf))
    return float(scores[group_ends[np.argmax(correct)]])


def auc(scores, same):
    negative_scores = np.sort(scores[~same])
    positives = scores[same]
    left = np.searchsorted(negative_scores, positives, side="left")
    right = np.searchsorted(negative_scores, positives, side="right")
    return float(np.mean((left + right) / (2 * len(negative_scores))))


def evaluate(file):
    with file.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    folds = np.array([int(row["fold_id"]) for row in rows])
    same = np.array([row["is_same"] == "1" for row in rows])
    scores = np.array([float(row["score"]) if row["score"] else np.nan for row in rows])
    valid = np.isfinite(scores)
    decisions = np.zeros(len(rows), dtype=bool)
    cutoffs, fold_accuracy = {}, []

    for fold in np.unique(folds):
        calibrate = (folds != fold) & valid
        test = folds == fold
        assert set(same[calibrate]) == {True, False}, "Calibration needs both pair labels."
        cutoff = choose_cutoff(scores[calibrate], same[calibrate])
        decisions[test] = scores[test] >= cutoff
        cutoffs[fold] = cutoff
        fold_accuracy.append(np.mean(valid[test] & (decisions[test] == same[test])))

    tp = int((valid & same & decisions).sum())
    tn = int((valid & ~same & ~decisions).sum())
    fp = int((valid & ~same & decisions).sum())
    fn = int((valid & same & ~decisions).sum())
    failed = int((~valid).sum())
    assert tp + tn + fp + fn + failed == len(rows)
    result = {
        "run": file.stem, "pairs": len(rows), "correct": tp + tn, "accuracy": (tp + tn) / len(rows),
        "fold_accuracy_sd": float(np.std(fold_accuracy)), "fmr": fp / (fp + tn),
        "fnmr": fn / (fn + tp), "false_matches": fp, "different_scored": fp + tn,
        "missed_matches": fn, "same_scored": fn + tp, "failed": failed,
        "failed_same": int((~valid & same).sum()), "failed_different": int((~valid & ~same).sum()),
        "auc": auc(scores[valid], same[valid]), "min_cutoff": min(cutoffs.values()), "max_cutoff": max(cutoffs.values()),
    }
    for i, row in enumerate(rows):
        row["cutoff"] = cutoffs[folds[i]]
        row["decision"] = ("same" if decisions[i] else "different") if valid[i] else "no_decision"
    return result, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--mode", choices=["detected", "aligned", "raw"], default="detected")
    args = parser.parse_args()
    summary = []
    pair_ids = None
    for file in sorted(args.folder.glob(f"{args.mode}_*.csv")):
        result, rows = evaluate(file)
        current_ids = [(row["pair_id"], row["fold_id"], row["is_same"]) for row in rows]
        if pair_ids is not None:
            assert pair_ids == current_ids, "The models did not use the same labeled pairs."
        pair_ids = current_ids
        summary.append(result)
        write_csv(args.folder / f"decisions-{file.name}", rows)
        print(f"{result['run']:18} {result['correct']}/{result['pairs']} correct | "
              f"FMR {result['fmr']:.2%} | FNMR {result['fnmr']:.2%} | "
              f"AUC {result['auc']:.4f} | no decision {result['failed']}")
    if not summary:
        parser.error("No model score files found.")
    write_csv(args.folder / f"summary-{args.mode}.csv", summary)


if __name__ == "__main__":
    main()
