import argparse
import csv
from pathlib import Path

import numpy as np


WIDTHS = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10)
TARGET_FMR = 0.01
REVIEW_LIMIT = 0.30
PAIR_KEYS = ("pair_id", "fold_id", "is_same", "image_a", "image_b")


def read_scores(folder, mode="detected", expected_pairs=None):
    scores = {}
    pairs = None
    for path in sorted(folder.glob(f"{mode}_*.csv")):
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        keys = [tuple(row[key] for key in PAIR_KEYS) for row in rows]
        if expected_pairs is not None and keys != expected_pairs:
            raise ValueError(f"Pair list differs from the requested reference in {path.name}")
        if pairs is not None and keys != pairs:
            raise ValueError(f"Pair lists differ in {path.name}")
        if not any(row["score"] for row in rows):
            raise ValueError(f"No scored pairs in {path.name}")
        pairs = keys
        scores[path.stem.removeprefix(f"{mode}_")] = np.array(
            [float(row["score"]) if row["score"] else np.nan for row in rows]
        )
    if pairs is None:
        raise ValueError(f"No model scores in {folder}")
    folds = np.array([int(pair[1]) for pair in pairs])
    same = np.array([pair[2] == "1" for pair in pairs])
    if list(np.unique(folds)) != list(range(1, 11)):
        raise ValueError(f"Expected all ten published folds in {folder}")
    return folds, same, scores, pairs


def choose_threshold(scores, same, allowed_false=None):
    order = np.argsort(-scores)
    values, labels = scores[order], same[order]
    ends = np.flatnonzero(np.r_[values[1:] != values[:-1], True])
    positives = np.cumsum(labels)[ends]
    false = ends + 1 - positives
    thresholds = np.r_[np.nextafter(values[0], np.inf), values[ends]]
    positives, false = np.r_[0, positives], np.r_[0, false]
    if allowed_false is None:
        index = np.argmax(positives - false)
    else:
        eligible = np.flatnonzero(false <= allowed_false)
        index = eligible[np.argmax(positives[eligible])]
    return float(thresholds[index])


def review_mask(scores, cutoff, width, direction):
    margin = scores - cutoff
    review = (np.abs(margin) <= width) & (width > 0)
    if direction in ("Reject review", "All rejects review"):
        review &= margin < 0
    elif direction == "Accept review":
        review &= margin >= 0
    return review


def predict(primary, secondary, cutoff, width, second_cutoff, direction):
    review = review_mask(primary, cutoff, width, direction)
    accepted = primary >= cutoff
    accepted[review] = secondary[review] >= second_cutoff
    return accepted, review


def calibrate(primary, secondary, same, direction, allowed_false):
    cutoff = choose_threshold(primary, same, allowed_false)
    baseline = primary >= cutoff
    if direction == "All rejects review":
        review = ~baseline
        budget = allowed_false
        if budget is not None:
            budget -= int((baseline & ~same).sum())
        second_cutoff = choose_threshold(secondary[review], same[review], budget)
        return cutoff, float("inf"), second_cutoff
    best = (int((baseline == same).sum()), 0)
    chosen = (cutoff, 0.0, 0.0)

    for width in WIDTHS[1:]:
        review = review_mask(primary, cutoff, width, direction)
        if not review.any() or review.mean() > REVIEW_LIMIT:
            continue
        budget = allowed_false
        if budget is not None:
            budget -= int((baseline & ~review & ~same).sum())
        second_cutoff = choose_threshold(secondary[review], same[review], budget)
        accepted, _ = predict(primary, secondary, cutoff, width, second_cutoff, direction)
        candidate = (int((accepted == same).sum()), -int(review.sum()))
        if candidate > best:
            best = candidate
            chosen = (cutoff, width, second_cutoff)
    return chosen


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(folder, mode="detected"):
    folds, same, scores, _ = read_scores(folder, mode)
    valid = np.isfinite(list(scores.values())).all(axis=0)
    positives, negatives = int((valid & same).sum()), int((valid & ~same).sum())
    assert positives and negatives
    no_decision = int((~valid).sum())
    methods = [(model, model, model) for model in scores]
    methods += [
        ("Reject review", "EdgeFace", "AdaFace"),
        ("All rejects review", "EdgeFace", "AdaFace"),
        ("Accept review", "EdgeFace", "AdaFace"),
        ("Two-sided review", "EdgeFace", "AdaFace"),
    ]
    if "AuraFace" in scores:
        methods.append(("Two-sided review", "EdgeFace", "AuraFace"))
    summaries, per_fold = [], []
    for policy, target in (("Max accuracy", None), ("1% calibration FMR", TARGET_FMR)):
        for method, first, second in methods:
            accepted = np.zeros(len(same), dtype=bool)
            checked = np.zeros(len(same), dtype=bool)
            preliminary = np.zeros(len(same), dtype=bool)
            fold_accuracies = []
            for fold in np.unique(folds):
                train = valid & (folds != fold)
                test = valid & (folds == fold)
                assert set(same[train]) == {False, True}
                budget = None if target is None else int(target * (~same[train]).sum())
                if first == second:
                    settings = (choose_threshold(scores[first][train], same[train], budget), 0.0, 0.0)
                else:
                    settings = calibrate(scores[first][train], scores[second][train],
                                         same[train], method, budget)
                train_predictions, _ = predict(scores[first][train], scores[second][train],
                                               *settings, method)
                if budget is not None:
                    assert int((train_predictions & ~same[train]).sum()) <= budget
                accepted[test], checked[test] = predict(scores[first][test], scores[second][test],
                                                        *settings, method)
                preliminary[test] = scores[first][test] >= settings[0]
                fold_accuracies.append((accepted[test] == same[test]).sum() / (folds == fold).sum())
                per_fold.append({
                    "policy": policy, "method": method, "fold": fold,
                    "primary": first, "secondary": second,
                    "primary_cutoff": settings[0], "review_width": settings[1],
                    "secondary_cutoff": settings[2] if settings[1] else "",
                    "calibration_pairs": int(train.sum()), "test_pairs": int(test.sum()),
                    "reviewed": int(checked[test].sum()),
                    "test_false_matches": int((accepted[test] & ~same[test]).sum()),
                    "test_missed_matches": int((~accepted[test] & same[test]).sum()),
                })
            fp = int((valid & ~same & accepted).sum())
            fn = int((valid & same & ~accepted).sum())
            correct = positives + negatives - fp - fn
            assert correct + fp + fn + no_decision == len(same)
            summaries.append({
                "policy": policy, "method": method, "primary": first, "secondary": second,
                "accuracy_all": correct / len(same), "accuracy_scored": correct / int(valid.sum()),
                "fold_accuracy_sd": float(np.std(fold_accuracies)),
                "fmr": fp / negatives, "fnmr": fn / positives, "false_matches": fp,
                "missed_matches": fn, "same_scored": positives, "different_scored": negatives,
                "no_decision": no_decision, "reviewed": int(checked.sum()),
                "rejected_to_accepted": int((valid & ~preliminary & accepted).sum()),
                "accepted_to_rejected": int((valid & preliminary & ~accepted).sum()),
                "corrected_by_review": int((checked & (preliminary != same) & (accepted == same)).sum()),
                "harmed_by_review": int((checked & (preliminary == same) & (accepted != same)).sum()),
                "review_fraction": float(checked[valid].mean()), "pairs": len(same),
            })
            variant = f"{method} ({second})" if first != second else method
            print(f"{policy:18} {variant:29} {correct}/{len(same)} correct | "
                  f"{fp} false matches | {fn} missed matches | {checked.sum()} reviewed")
    prefix = "cascade" if mode == "detected" else f"cascade-{mode}"
    write_csv(folder / f"{prefix}-summary.csv", summaries)
    write_csv(folder / f"{prefix}-by-fold.csv", per_fold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--mode", choices=("detected", "aligned", "raw"), default="detected")
    args = parser.parse_args()
    evaluate(args.results, args.mode)
