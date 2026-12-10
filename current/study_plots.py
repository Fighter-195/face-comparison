"""Plot measured score distributions, operating curves, and CPU results."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, ScalarFormatter
import numpy as np
from sklearn.metrics import roc_curve

from study_embeddings import OUT, ROOT, STUDY_MODELS





def read_csv(name):
    with (OUT / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def score_plots():
    thresholds = {(r["dataset"], r["model"], r["operating"]): float(r["threshold"])
                  for r in read_csv("metrics.csv") if r["protocol"] == "identity_disjoint"
                  and r["variant"] == "frozen"}
    for path in sorted(OUT.glob("*.heldout.npz")):
        dataset = path.name.removesuffix(".heldout.npz")
        with np.load(path, allow_pickle=False) as data:
            labels = data["labels"]
            models = [name for name in STUDY_MODELS if f"score|{name}|frozen|balanced" in data]
            nrows = (len(models) + 2) // 3
            figure, axes = plt.subplots(nrows, 3, figsize=(13, 3.6*nrows), sharex=True, squeeze=False)
            operating_fig, operating_axes = plt.subplots(nrows, 3, figsize=(13, 3.6*nrows),
                                                         sharex=True, sharey=True, squeeze=False)
            curves, (roc, det) = plt.subplots(1, 2, figsize=(12, 4.8))
            for axis, tradeoff, name in zip(axes.flat, operating_axes.flat, models):
                scores = data[f"score|{name}|frozen|balanced"]
                valid = np.isfinite(scores)
                if np.any(np.abs(scores[valid]) > 1):
                    raise ValueError(f"Out-of-range cosine score for {dataset} {name}")
                for same, color, caption in [(False, "#aa432e", "Different"), (True, "#236690", "Same")]:
                    values = scores[valid & (labels == same)]
                    if values.size:
                        axis.hist(values, bins=np.linspace(-1, 1, 65),
                                  weights=np.full(values.size, 1 / values.size),
                                  histtype="step", linewidth=1.7, color=color, label=caption)
                for operating, style, caption in [("balanced", "--", "Report cutoff"),
                                                    ("fmr_1pct", ":", "1% calibration FMR cutoff")]:
                    cutoff = thresholds[dataset, name, operating]
                    if np.isfinite(cutoff):
                        axis.axvline(cutoff, color="#242424", linestyle=style, label=caption)
                axis.set_title(name)
                axis.set_ylabel("Pairs in bin (% of class)")
                axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
                axis.set_xlabel("Cosine similarity")
                axis.set_xlim(-1, 1)
                axis.set_xticks(np.linspace(-1, 1, 5))
                axis.tick_params(axis="x", labelbottom=True)
                fmr, tpr, grid = roc_curve(labels[valid], scores[valid], drop_intermediate=False)
                tradeoff.plot(grid[1:], fmr[1:], label="FMR", color="#aa432e")
                tradeoff.plot(grid[1:], 1-tpr[1:], label="FNMR", color="#236690")
                tradeoff.set(title=name, xlabel="Cosine cutoff", ylabel="Error rate",
                             xlim=(-1, 1), ylim=(0, 1))
                tradeoff.set_xticks(np.linspace(-1, 1, 5))
                tradeoff.tick_params(axis="x", labelbottom=True)
                tradeoff.yaxis.set_major_formatter(PercentFormatter(xmax=1))
                tradeoff.grid(alpha=.2)
                roc.plot(fmr, tpr, label=name)
                keep = (fmr > 0) & (fmr <= .25)
                det.plot(fmr[keep], 1-tpr[keep], label=name)
            for axis in list(axes.flat)[len(models):]:
                axis.set_visible(False)
            for tradeoff in list(operating_axes.flat)[len(models):]:
                tradeoff.set_visible(False)
            axes.flat[0].legend(fontsize=8)
            figure.suptitle(f"{dataset} cosine scores for scored held-out pairs")
            figure.tight_layout()
            figure.savefig(OUT / f"{dataset}-similarities.png", dpi=165)
            plt.close(figure)
            roc.set(xlim=(0, .15), ylim=(.45, 1.005), xlabel="False match rate", ylabel="True match rate", title="ROC detail")
            det.set(xscale="log", xlim=(.0002,.25), ylim=(0,.6), xlabel="False match rate",
                    ylabel="False non-match rate", title="Error trade-off")
            for axis in (roc, det):
                axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
                axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
                axis.grid(alpha=.25)
                axis.legend(fontsize=8)
            operating_axes.flat[0].legend()
            operating_fig.suptitle(f"{dataset} error rates across cosine cutoffs, descriptive scored-pair sweep")
            operating_fig.tight_layout()
            operating_fig.savefig(OUT / f"{dataset}-threshold-sweep.png", dpi=165)
            plt.close(operating_fig)
            curves.suptitle(f"{dataset} — scored pairs; low rates are based on few errors")
            curves.tight_layout()
            curves.savefig(OUT / f"{dataset}-operating-curves.png", dpi=165)
            plt.close(curves)


def resource_plot():
    file = OUT / "cpu_profile.csv"
    if not file.exists():
        return
    rows = [row for row in read_csv(file.name) if row["model"] != "YuNet"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    rows.sort(key=lambda row: float(row["processing_p95_ms"]), reverse=True)
    names = [row["model"] for row in rows]
    for axis, fields, labels, title in [
        (axes[0], ("processing_p50_ms", "processing_p95_ms"), ("p50", "p95"), "Warm processing per pair (ms)"),
        (axes[1], ("after_warmup_rss_mib", "process_peak_rss_mib"), ("After first pair", "Process peak"), "Process RSS (MiB)"),
    ]:
        levels = np.arange(len(names))
        for shift, field, label, color in zip((-.16,.16),fields,labels,("#236690","#aa432e")):
            axis.barh(levels+shift, [float(row[field]) for row in rows], height=.32, color=color, label=label)
        axis.set_yticks(levels, names)
        axis.set_title(title)
        axis.legend()
        axis.grid(axis="x", alpha=.2)
    figure.tight_layout()
    figure.savefig(OUT / "cpu-comparison.png", dpi=165)


def accuracy_latency_plot():
    profiles = {row["model"]: float(row["processing_p95_ms"]) for row in read_csv("cpu_profile.csv")}
    metrics = read_csv("metrics.csv")
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for dataset, axis in zip(("CALFW", "XQLFW"), axes):
        for row in metrics:
            name = row["model"]
            if (row["dataset"], row["protocol"], row["operating"], row["variant"]) != (
                dataset, "identity_disjoint", "balanced", "frozen"
            ):
                continue
            latency = profiles[name]
            accuracy = 100 * float(row["correct_per_attempt"])
            axis.scatter(latency, accuracy, color="#236690")
            display_name = {"AdaFace": "AdaFace IR-18", "AdaFaceIR101": "AdaFace IR-101"}.get(name, name)
            offset = (4, -11) if name == "SFace" else (4, 5)
            axis.annotate(display_name, (latency, accuracy), xytext=offset,
                          textcoords="offset points", fontsize=8)
        axis.axhline(95, color="#aa432e", linestyle="--", label="95% target")
        axis.set(xscale="log", xlabel="Warm CPU p95 latency on CALFW (ms)", title=dataset)
        axis.set_xticks([30, 50, 100, 200, 300])
        axis.xaxis.set_major_formatter(ScalarFormatter())
        axis.grid(alpha=.25)
        axis.margins(x=.28, y=.13)
    axes[0].set_ylabel("Identity-disjoint correct per attempt (%)")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(OUT / "accuracy-latency.png", dpi=165)
    plt.close(figure)


if __name__ == "__main__":
    score_plots()
    resource_plot()
    if (OUT / "cpu_profile.csv").exists():
        accuracy_latency_plot()
