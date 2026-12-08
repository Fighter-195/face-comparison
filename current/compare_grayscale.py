import argparse
import csv
from pathlib import Path

import numpy as np

from compare_cascade import choose_threshold, read_scores


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COLOR = ROOT / "runs" / "CALFW-ir101-edgeface-fallback-cuda"
DEFAULT_GRAYSCALE = ROOT / "runs" / "CALFW-grayscale-cuda"


def cross_validated_predictions(scores, folds, same, valid):
    predictions = np.zeros(len(same), dtype=bool)
    for fold in np.unique(folds):
        train = valid & (folds != fold)
        test = valid & (folds == fold)
        if set(same[train]) != {False, True}:
            raise ValueError(f"Fold {fold} training data must include both pair classes.")
        cutoff = choose_threshold(scores[train], same[train])
        predictions[test] = scores[test] >= cutoff
    return predictions


def compare_model(name, color_scores, gray_scores, folds, same):
    color_valid = np.isfinite(color_scores)
    gray_valid = np.isfinite(gray_scores)
    common = color_valid & gray_valid
    if not common.any():
        raise ValueError(f"No common scored pairs for {name}.")

    color_predictions = cross_validated_predictions(color_scores, folds, same, common)
    gray_predictions = cross_validated_predictions(gray_scores, folds, same, common)
    rows = {
        "model": name,
        "pairs_total": len(same),
        "color_scored": int(color_valid.sum()),
        "grayscale_scored": int(gray_valid.sum()),
        "common_scored": int(common.sum()),
        "color_missing": int((~color_valid).sum()),
        "grayscale_missing": int((~gray_valid).sum()),
    }
    for label, suffix in ((True, "same"), (False, "different")):
        selected = common & (same == label)
        color_values = color_scores[selected]
        gray_values = gray_scores[selected]
        delta = gray_values - color_values
        rows[f"color_{suffix}_mean"] = float(color_values.mean())
        rows[f"grayscale_{suffix}_mean"] = float(gray_values.mean())
        rows[f"mean_score_change_{suffix}"] = float(delta.mean())
        rows[f"fraction_scores_increased_{suffix}"] = float((delta > 0).mean())

    for variant, predictions in (
        ("color", color_predictions),
        ("grayscale", gray_predictions),
    ):
        rows[f"{variant}_accuracy_common"] = float(
            (predictions[common] == same[common]).mean()
        )
        rows[f"{variant}_false_matches_common"] = int(
            (common & ~same & predictions).sum()
        )
        rows[f"{variant}_missed_matches_common"] = int(
            (common & same & ~predictions).sum()
        )
    return rows


def compare(color_folder, grayscale_folder, output):
    folds, same, color_detected, detected_pairs = read_scores(color_folder, "detected")
    gray_folds, gray_same, gray_detected, _ = read_scores(
        grayscale_folder, "detected", expected_pairs=detected_pairs
    )
    if not np.array_equal(folds, gray_folds) or not np.array_equal(same, gray_same):
        raise ValueError("Detected color and grayscale pair metadata do not match.")

    if "AdaFaceIR101" not in color_detected or "AdaFaceIR101" not in gray_detected:
        raise ValueError("Both folders must contain detected_AdaFaceIR101.csv.")
    comparison = compare_model(
        "AdaFaceIR101",
        color_detected["AdaFaceIR101"],
        gray_detected["AdaFaceIR101"],
        folds,
        same,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparison))
        writer.writeheader()
        writer.writerow(comparison)

    print(
        f"AdaFaceIR101 only: common={comparison['common_scored']}/"
        f"{comparison['pairs_total']}, "
        f"same mean {comparison['color_same_mean']:.4f} -> "
        f"{comparison['grayscale_same_mean']:.4f} "
        f"(delta {comparison['mean_score_change_same']:+.4f}), "
        f"different mean {comparison['color_different_mean']:.4f} -> "
        f"{comparison['grayscale_different_mean']:.4f} "
        f"(delta {comparison['mean_score_change_different']:+.4f}), "
        f"10-fold CV accuracy {comparison['color_accuracy_common']:.4f} -> "
        f"{comparison['grayscale_accuracy_common']:.4f}"
    )
    print(f"Comparison saved: {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare color and grayscale AdaFaceIR101 CALFW scores using fold-wise cutoffs."
    )
    parser.add_argument("--color", type=Path, default=DEFAULT_COLOR)
    parser.add_argument("--grayscale", type=Path, default=DEFAULT_GRAYSCALE)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_GRAYSCALE / "grayscale-comparison.csv",
    )
    args = parser.parse_args()
    compare(args.color, args.grayscale, args.out)


if __name__ == "__main__":
    main()
