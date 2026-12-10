import argparse
from pathlib import Path

import numpy as np

from compare_cascade import calibrate, choose_threshold, predict, read_scores, write_csv


def evaluate(folder):
    folds, same, detected, pairs = read_scores(folder)
    _, _, raw, _ = read_scores(folder, "raw", expected_pairs=pairs)

    primary, second = detected["EdgeFace"], detected["AdaFace"]
    passed = np.isfinite(primary) & np.isfinite(second)
    rejected = ~passed
    baseline = np.zeros(len(same), dtype=bool)
    reviewed = np.zeros(len(same), dtype=bool)
    for fold in np.unique(folds):
        train = (folds != fold) & passed
        test = (folds == fold) & passed
        settings = calibrate(primary[train], second[train], same[train], "Two-sided review", None)
        baseline[test] = primary[test] >= settings[0]
        reviewed[test], _ = predict(primary[test], second[test], *settings, "Two-sided review")

    rows = []
    for name, accepted in (("EdgeFace", baseline), ("EdgeFace + AdaFace review", reviewed)):
        for fallback in ("None", *raw):
            scored = passed.copy()
            final = accepted.copy()
            if fallback != "None":
                values = raw[fallback]
                valid = np.isfinite(values)
                for fold in np.unique(folds):
                    train = (folds != fold) & valid
                    test = (folds == fold) & rejected & valid
                    cutoff = choose_threshold(values[train], same[train])
                    final[test] = values[test] >= cutoff
                    scored[test] = True
            recovered = rejected & scored
            correct = int((scored & (final == same)).sum())
            rows.append({
                "primary": name, "fallback": fallback, "pairs": len(same), "scored": int(scored.sum()),
                "correct": correct, "accuracy_all": correct / len(same),
                "false_matches": int((scored & ~same & final).sum()),
                "missed_matches": int((scored & same & ~final).sum()),
                "fallback_pairs": int(recovered.sum()),
                "fallback_correct": int((recovered & (final == same)).sum()),
                "added_false_matches": int((recovered & ~same & final).sum()),
                "added_missed_matches": int((recovered & same & ~final).sum()),
            })
    write_csv(folder / "fallback-summary.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    evaluate(parser.parse_args().results)
