"""Independently reproduce the selected FaceTransformer policy from cached vectors."""

import argparse
import csv


import numpy as np
from sklearn.metrics import confusion_matrix

from dataset import read_pairs, write_csv
from study_embeddings import ROOT
from study_evaluate import identity, split_identity
from study_integrity import independent_cutoff

OUT = ROOT / "runs/verification-audit"


def score(pairs, names, vectors):
    index = dict(zip(names, vectors))
    return np.array([np.clip(np.sum(index[p["image_a"]] * index[p["image_b"]]), -1, 1)
                     if p["image_a"] in index and p["image_b"] in index else np.nan
                     for p in pairs])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("CALFW", "XQLFW"), default="XQLFW")
    dataset = parser.parse_args().dataset
    pairs = read_pairs(ROOT / "datasets" / dataset)
    labels = np.array([p["is_same"] == "1" for p in pairs])
    group = np.array([[split_identity(p[key]) for key in ("image_a", "image_b")] for p in pairs])
    cal, test = (np.all(group == i, axis=1) for i in (1, 2))
    names = np.array([[identity(p[key]) for key in ("image_a", "image_b")] for p in pairs])
    assert not set(names[cal].ravel()) & set(names[test].ravel())
    with np.load(OUT / f"{dataset}_face_transformer_vectors_center_retry.npz", allow_pickle=False) as data:
        expected = {p[key] for p, keep in zip(pairs, cal | test) if keep for key in ("image_a", "image_b")}
        previous = set()
        for route in ("mesh", "aligned", "complete"):
            route_names = data[f"{route}_names"]
            route_vectors = data[f"{route}_vectors"]
            if (route_vectors.shape != (len(route_names), 512)
                    or len(set(route_names)) != len(route_names)
                    or not np.allclose(np.linalg.norm(route_vectors, axis=1), 1, atol=1e-4)):
                raise ValueError(f"Invalid cached vectors for {dataset} {route}")
            if not previous <= set(route_names) <= expected:
                raise ValueError(f"Invalid cached image list for {dataset} {route}")
            previous = set(route_names)
        if previous != expected:
            raise ValueError(f"Incomplete cache for {dataset}")
        aligned = score(pairs, data["aligned_names"], data["aligned_vectors"])
        complete = score(pairs, data["complete_names"], data["complete_vectors"])
    has_alignment = np.isfinite(aligned)
    assert np.isfinite(complete[cal | test]).all()
    # Verify the reported cutoff from the exact float32 summation used when scores were exported.

    from study_preprocessing_ablation import paired_scores
    with np.load(OUT / f"{dataset}_face_transformer_vectors_center_retry.npz", allow_pickle=False) as data:
        aligned_export = paired_scores(pairs, dict(zip(data["aligned_names"], data["aligned_vectors"])))
        complete_export = paired_scores(pairs, dict(zip(data["complete_names"], data["complete_vectors"])))
    np.testing.assert_allclose(aligned, aligned_export, atol=5e-7, equal_nan=True)
    np.testing.assert_allclose(complete, complete_export, atol=5e-7, equal_nan=True)
    calibration = cal & has_alignment
    raw_calibration = cal & ~has_alignment
    aligned_cutoff = independent_cutoff(aligned_export[calibration], labels[calibration], None)
    if np.unique(labels[raw_calibration]).size == 2:
        raw_cutoff = independent_cutoff(complete_export[raw_calibration], labels[raw_calibration], None)
    else:
        raw_cutoff = aligned_cutoff
    with (OUT / f"{dataset}_face_transformer_center_retry.csv").open(encoding="utf-8", newline="") as stream:
        row = next(r for r in csv.DictReader(stream) if r["preprocessing"] == "separate aligned and raw cutoffs")
    assert aligned_cutoff == float(row["cutoff"]) and raw_cutoff == float(row["raw_cutoff"])
    prediction = np.where(has_alignment, aligned_export >= aligned_cutoff, complete_export >= raw_cutoff)
    audit = []
    for route, mask in (("aligned", test & has_alignment), ("raw_fallback", test & ~has_alignment), ("total", test)):
        tn, fp, fn, tp = map(int, confusion_matrix(labels[mask], prediction[mask], labels=[False, True]).ravel())
        audit.append(dict(route=route, pairs=int(mask.sum()), correct=tp+tn, tp=tp, tn=tn, fp=fp, fn=fn))
    for key in ("tp", "tn", "fp", "fn", "pairs"):
        assert int(row[key]) == audit[-1][key]
    assert audit[-1]["correct"] / int(test.sum()) == float(row["correct_per_attempt"])
    with np.load(OUT / f"{dataset}.heldout.npz", allow_pickle=False) as old:
        assert np.array_equal(old["pair_ids"], [p["pair_id"] for p, keep in zip(pairs, test) if keep])
        baseline = old["decision|AdaFaceIR101 + EdgeFace review + FaceNet fallback|cascade|balanced"] == labels[test]
    change = (prediction[test] == labels[test]).astype(int) - baseline.astype(int)
    _, indices = np.unique(names[test], return_inverse=True)
    first, second = indices.reshape(-1, 2).T
    weights = np.random.default_rng(2048).poisson(1, size=(2000, int(indices.max()) + 1))
    pair_weights = weights[:, first] * np.where(first == second, 1, weights[:, second])
    low, high = np.quantile(pair_weights @ change / pair_weights.sum(axis=1), [.025, .975])
    for r in audit:
        r.update(aligned_calibration_pairs=int(calibration.sum()), raw_calibration_pairs=int(raw_calibration.sum()),
                 raw_calibration_impostors=int((raw_calibration & ~labels).sum()),
                 aligned_cutoff=aligned_cutoff, raw_cutoff=raw_cutoff,
                 gain_pp=100*change.mean(), approximate_lo_pp=100*low, approximate_hi_pp=100*high)
    write_csv(OUT / f"{dataset}_face_transformer_verified.csv", audit)
    write_csv(OUT / f"{dataset}_final_pair_scores.csv", [
        {
            "partition": "calibration" if cal[i] else "test",
            "route": "aligned" if has_alignment[i] else "raw_fallback",
            "is_same": int(labels[i]),
            "cosine": aligned_export[i] if has_alignment[i] else complete_export[i],
        }
        for i in np.flatnonzero(cal | test)
    ])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for axis, title, mask, scores, cutoff in (
        (axes[0], "Both faces aligned", test & has_alignment, aligned_export, aligned_cutoff),
        (axes[1], "Center crop used", test & ~has_alignment, complete_export, raw_cutoff),
    ):
        for genuine, label, color in ((True, "Genuine", "#236690"), (False, "Impostor", "#aa432e")):
            values = scores[mask & (labels == genuine)]
            if values.size:
                axis.hist(values, bins=np.linspace(-1, 1, 41),
                          weights=np.full(values.size, 1 / values.size), histtype="step",
                          label=f"{label} ({values.size})", linewidth=1.7, color=color)
        axis.axvline(cutoff, linestyle="--", color="#292929", label=f"Cutoff {cutoff:.3f}")
        axis.set(title=title, xlabel="Cosine similarity", ylabel="Pairs in bin (% of class)", xlim=(-1, 1))
        axis.set_xticks(np.linspace(-1, 1, 5))
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.legend(fontsize=8)
    figure.suptitle(f"{dataset} held-out FaceTransformer scores by route")
    figure.tight_layout()
    figure.savefig(OUT / f"{dataset}_face_transformer_scores.png", dpi=165)
    plt.close(figure)
    print(audit, flush=True)


if __name__ == "__main__":
    main()
