"""Plot the test-pair cosine scores and the fixed XQLFW decision cutoffs."""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from replay_final import AUDIT, replay


def main():
    thresholds, _ = replay("XQLFW")
    with (AUDIT / "XQLFW_final_pair_scores.csv").open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["partition"] == "test"]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4.65), layout="constrained")
    for axis, (route, name) in zip(axes, (("aligned", "Both faces aligned"), ("raw_fallback", "Center-crop fallback"))):
        cutoff = thresholds[route]
        axis.axhspan(cutoff, 1, color="#dceeea", alpha=.65)
        axis.axhline(cutoff, color="#172b3d", linestyle=(0, (2, 2)), linewidth=1.4, zorder=3)
        axis.text(.985, cutoff - .045, f"Cutoff {cutoff:.3f}", transform=axis.get_yaxis_transform(),
                  ha="right", va="top", fontsize=10, color="#172b3d")
        labels = []
        for position, label, title, color in (
            (0, "0", "Impostor pairs", "#a5431a"), (1, "1", "Genuine pairs", "#165b85"),
        ):
            scores = np.sort([float(r["cosine"]) for r in rows if r["route"] == route and r["is_same"] == label])
            positions = position + np.linspace(-.27, .27, len(scores))
            axis.scatter(positions, scores, s=13 if route == "raw_fallback" else 9, color=color,
                         alpha=.85 if route == "raw_fallback" else .62, edgecolors="none", zorder=4)
            errors = scores >= cutoff if label == "0" else scores < cutoff
            axis.scatter(positions[errors], scores[errors], s=34, facecolors="none",
                         edgecolors="#101923", linewidths=.8, zorder=5)
            labels.append(f"{title}\nn = {len(scores)}")
        axis.set(title=name, ylim=(.60, 1), xlim=(-.42, 1.42), xticks=(0, 1), xticklabels=labels,
                 yticks=(.60, .65, .70, .75, .80, .85, .90, .95, 1))
        axis.grid(axis="y", color="#dce3e8", linewidth=.8)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Cosine similarity")
    fig.supxlabel("Vertical axis zoomed to show every observed score", fontsize=9, color="#435465")
    fig.savefig(AUDIT / "XQLFW-final-cosine-cutoffs.png", dpi=220, facecolor="white")


if __name__ == "__main__":
    main()
