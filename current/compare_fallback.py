import argparse
from pathlib import Path

import numpy as np

from compare_cascade import WIDTHS, calibrate, choose_threshold, predict, read_scores, review_mask, write_csv


def evaluate(folder, primary_model="EdgeFace", review_model="AdaFace", review_width=None,
             fallback_calibration="all", calibration_folder=None):
    folds, same, detected, pairs = read_scores(folder)
    _, _, raw, _ = read_scores(folder, "raw", expected_pairs=pairs)

    if calibration_folder is None:
        calibration_folds, labels, calibration_detected, calibration_raw = folds, same, detected, raw
    else:
        if calibration_folder.resolve() == folder.resolve():
            raise ValueError("External calibration must use a separate dataset.")
        calibration_folds, labels, calibration_detected, calibration_pairs = read_scores(calibration_folder)
        if set(calibration_pairs) == set(pairs):
            raise ValueError("External calibration and test pair lists are identical.")
        _, _, calibration_raw, _ = read_scores(calibration_folder, "raw", expected_pairs=calibration_pairs)

    missing = {primary_model, review_model} - (detected.keys() & calibration_detected.keys())
    if missing:
        raise ValueError(f"Missing detected scores for {', '.join(sorted(missing))}")
    primary, second = detected[primary_model], detected[review_model]
    passed = np.isfinite(primary) & np.isfinite(second)
    rejected = ~passed
    train_primary, train_second = calibration_detected[primary_model], calibration_detected[review_model]
    train_passed = np.isfinite(train_primary) & np.isfinite(train_second)
    # A single full-data calibration for external evaluation, or one per held-out fold.
    splits = (
        [(np.ones(len(labels), dtype=bool), np.ones(len(same), dtype=bool))]
        if calibration_folder is not None
        else [(calibration_folds != fold, folds == fold) for fold in np.unique(folds)]
    )
    baseline = np.zeros(len(same), dtype=bool)
    reviewed = np.zeros(len(same), dtype=bool)
    review_count = 0
    for calibration_split, test_split in splits:
        train = calibration_split & train_passed
        test = test_split & passed
        if review_width is None:
            settings = calibrate(train_primary[train], train_second[train], labels[train],
                                 "Two-sided review", None)
        else:
            cutoff = choose_threshold(train_primary[train], labels[train])
            borderline = train & review_mask(train_primary, cutoff, review_width, "Two-sided review")
            if borderline.any():
                settings = (cutoff, review_width, choose_threshold(train_second[borderline], labels[borderline]))
            else:
                settings = (cutoff, 0.0, 0.0)
        baseline[test] = primary[test] >= settings[0]
        reviewed[test], checked = predict(primary[test], second[test], *settings, "Two-sided review")
        review_count += int(checked.sum())

    rows = []
    for name, accepted, checked in (
        (primary_model, baseline, 0),
        (f"{primary_model} + {review_model} review", reviewed, review_count),
    ):
        for fallback in ("None", *sorted(raw.keys() & calibration_raw.keys())):
            scored = passed.copy()
            final = accepted.copy()
            if fallback != "None":
                values = raw[fallback]
                valid = np.isfinite(values)
                train_values = calibration_raw[fallback]
                train_valid = np.isfinite(train_values)
                for calibration_split, test_split in splits:
                    train = calibration_split & train_valid
                    test = test_split & rejected & valid
                    if fallback_calibration == "blocked":
                        train &= ~train_passed
                    if not test.any():
                        continue
                    if not (labels[train].any() and (~labels[train]).any()):
                        raise ValueError(f"Fallback {fallback} needs both labels in its calibration split")
                    cutoff = choose_threshold(train_values[train], labels[train])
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
                "reviewed_pairs": checked,
            })
    prefix = "fallback-summary" if review_width is None else f"fallback-summary-width-{review_width:g}"
    suffix = "-blocked-calibration" if fallback_calibration == "blocked" else ""
    if calibration_folder is not None:
        suffix += f"-from-{calibration_folder.name}"
    write_csv(folder / f"{prefix}{suffix}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--primary", default="EdgeFace", help="Primary detected-score model")
    parser.add_argument("--review", default="AdaFace", help="Model for borderline detected scores")
    parser.add_argument("--review-width", type=float, choices=WIDTHS[1:],
                        help="Require a fixed review band instead of calibrating its width")
    parser.add_argument("--fallback-calibration", choices=("all", "blocked"), default="all",
                        help="Fit fallback cutoffs on all raw pairs or only detector-blocked pairs")
    parser.add_argument("--calibration", type=Path,
                        help="Fit all cutoffs on this separate dataset and keep them fixed on the test set")
    args = parser.parse_args()
    evaluate(args.results, args.primary, args.review, args.review_width, args.fallback_calibration,
             args.calibration)
