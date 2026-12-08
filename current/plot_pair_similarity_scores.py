import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare_cascade import PAIR_KEYS, read_scores


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "runs" / "CALFW-ir101-edgeface-fallback-cuda"
DEFAULT_PLOT = DEFAULT_RESULTS / "calfw_pair_similarity.png"
DEFAULT_CSV = DEFAULT_RESULTS / "calfw_pair_similarity_scores.csv"
COLORS = {True: "#1976D2", False: "#E65100"}
LABELS = {True: "Same person", False: "Different people"}


def export_scores(path, pairs, model_scores):
    path.parent.mkdir(parents=True, exist_ok=True)
    model_names = list(model_scores)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow((*PAIR_KEYS, *model_names))
        for index, pair in enumerate(pairs):
            scores = [
                "" if not np.isfinite(values[index]) else f"{values[index]:.8f}"
                for values in model_scores.values()
            ]
            writer.writerow((*pair, *scores))


def print_score_summary(labels, model_scores):
    print(f"Pair rows: {len(labels):,}")
    for model, scores in model_scores.items():
        print(f"\n{model}")
        for same in (True, False):
            values = scores[(labels == same) & np.isfinite(scores)]
            if not len(values):
                raise ValueError(f"No valid {LABELS[same].lower()} scores for {model}.")
            print(
                f"  {LABELS[same]}: {len(values):,} pairs, "
                f"mean={values.mean():.4f}, median={np.median(values):.4f}, "
                f"min={values.min():.4f}, max={values.max():.4f}"
            )


def plot_scores(path, labels, model_scores):
    model_names = list(model_scores)
    figure, axes = plt.subplots(
        len(model_names), 1, figsize=(13, 4.0 * len(model_names)), squeeze=False
    )
    for axis, model in zip(axes[:, 0], model_names):
        scores = model_scores[model]
        for same in (True, False):
            values = scores[(labels == same) & np.isfinite(scores)]
            axis.plot(
                np.arange(1, len(values) + 1),
                values,
                color=COLORS[same],
                linestyle=":",
                linewidth=0.9,
                marker=".",
                markersize=2.2,
                label=LABELS[same],
            )
        axis.set_title(model)
        axis.set_xlabel("Pair index within class")
        axis.set_ylabel("Cosine similarity")
        axis.set_ylim(-1.0, 1.0)
        axis.grid(True, alpha=0.2)
        axis.legend()

    figure.suptitle("CALFW pair cosine similarities: same vs different")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(
        description="Plot saved CALFW cosine scores for same-person and different-person pairs."
    )
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--plot", type=Path, default=DEFAULT_PLOT)
    parser.add_argument("--scores-csv", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()

    _, same, detected, pairs = read_scores(args.results, "detected")
    _, raw_same, raw, _ = read_scores(args.results, "raw", expected_pairs=pairs)
    if not np.array_equal(same, raw_same):
        raise ValueError("Same/different labels differ between detected and raw score files.")

    model_scores = {
        name: detected[name]
        for name in ("AdaFaceIR101", "EdgeFace")
        if name in detected
    }
    if "FaceNet" in raw:
        model_scores["FaceNet"] = raw["FaceNet"]
    if not model_scores:
        raise ValueError(f"No supported model score files found in {args.results}.")

    export_scores(args.scores_csv, pairs, model_scores)
    print_score_summary(same, model_scores)
    plot_scores(args.plot, same, model_scores)
    print(f"\nPlot saved: {args.plot.resolve()}")
    print(f"Pair scores saved: {args.scores_csv.resolve()}")


if __name__ == "__main__":
    main()
