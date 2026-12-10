"""Freeze all model settings on CALFW and test them on XQLFW."""

import os
from pathlib import Path

import numpy as np
import torch

from dataset import read_pairs, write_csv
from study_embeddings import ROOT, STUDY_MODELS
from study_evaluate import (cosine_scores, decision, fit_head, identity, metrics,
                            split_identity, threshold, vectors_and_indices)
from study_policies import policy_scores

OUT = Path(os.environ.get("FACE_STUDY_OUT", ROOT / "runs/verification-audit")).resolve()


def identities(pairs):
    return np.array([[identity(p[key]) for key in ("image_a", "image_b")] for p in pairs])


def main():
    torch.set_num_threads(4)
    source = read_pairs(ROOT / "datasets/CALFW")
    target = read_pairs(ROOT / "datasets/XQLFW")
    pairs = source + target
    labels = np.array([p["is_same"] == "1" for p in pairs])
    source_fit = np.array([[split_identity(p[key]) == 0 for key in ("image_a", "image_b")]
                           for p in source])
    fit = np.r_[source_fit.all(axis=1), np.zeros(len(target), dtype=bool)]
    cal = np.r_[(~source_fit).all(axis=1), np.zeros(len(target), dtype=bool)]
    assert not set(identities(pairs)[fit].ravel()) & set(identities(pairs)[cal].ravel())
    shared = set(identities(source).ravel())
    unseen = ~np.isin(identities(target), list(shared)).any(axis=1)
    test = np.arange(len(pairs)) >= len(source)
    masks = {"all_XQLFW_pairs": test, "XQLFW_identities_absent_from_CALFW": np.r_[test[:len(source)], unseen]}
    rows, fixed, evidence = [], {}, {"target_pair_ids": np.array([p["pair_id"] for p in target]),
                                    "target_labels": labels[test], "target_no_source_identity": unseen}

    def evaluate(name, variant, scores, route=None):
        available = cal & np.isfinite(scores)
        for point, cap in (("balanced", None), ("fmr_1pct", .01)):
            cutoff = threshold(scores[available], labels[available], cap)
            predicted = decision(scores, cutoff)
            cal_row = metrics(labels[cal], predicted[cal])
            assert cap is None or cal_row["fmr"] <= cap
            key = f"{name}|{variant}|{point}"
            evidence["score|" + key] = scores[test]
            evidence["decision|" + key] = predicted[test]
            for cohort, mask in masks.items():
                rows.append(dict(model=name, variant=variant, operating=point, cohort=cohort,
                                 cutoff=cutoff, calibration_pairs=int(cal.sum()),
                                 calibration_scored=cal_row["scored"], calibration_fmr=cal_row["fmr"],
                                 review_count=int(np.sum(mask & (route == "review"))) if route is not None else 0,
                                 raw_fallback_count=int(np.sum(mask & (route == "raw_fallback"))) if route is not None else 0,
                                 **metrics(labels[mask], predicted[mask], scores[mask])))

    for name in STUDY_MODELS:
        first = vectors_and_indices(OUT / f"CALFW_{name}.npz", source)
        second = vectors_and_indices(OUT / f"XQLFW_{name}.npz", target)
        scores = np.r_[cosine_scores(*first), cosine_scores(*second)]
        fixed[name] = scores
        evaluate(name, "frozen", scores)
        vectors, a, b, valid = first
        scale = fit_head(vectors, a, b, fit[:len(source)] & valid, labels[:len(source)])
        adjusted = []
        for vectors, a, b, valid in (first, second):
            weighted = vectors * scale
            weighted /= np.linalg.norm(weighted, axis=1, keepdims=True)
            adjusted.append(cosine_scores(weighted, a, b, valid))
        evaluate(name, "CALFW_fitted_head", np.concatenate(adjusted))

    raw = np.concatenate([cosine_scores(*vectors_and_indices(OUT / f"{name}-raw_FaceNet.npz", pairs))
                          for name, pairs in (("CALFW", source), ("XQLFW", target))])
    for name, scores, route in policy_scores(fixed, raw, fit, labels, threshold):
        evaluate(name, "fixed_policy", scores, route)
    # The comparable fixed-cutoff IR-101 fallback uses the same score normalization
    # and one global calibration rule as the other two-route policies.
    from study_policies import standardize

    primary = standardize(fixed["AdaFaceIR101"], fit, labels)
    secondary = standardize(raw, fit, labels)
    route = np.where(np.isfinite(primary), "primary", "raw_fallback")
    evaluate("IR-101 + raw FaceNet fallback", "fixed_policy",
             np.where(np.isfinite(primary), primary, secondary), route)
    write_csv(OUT / "fixed_CALFW_to_XQLFW.csv", rows)
    np.savez_compressed(OUT / "fixed_CALFW_to_XQLFW_evidence.npz", **evidence)
    print(f"Fit {fit.sum()} CALFW pairs; calibrated on {cal.sum()}; tested {len(target)} XQLFW pairs, "
          f"including {unseen.sum()} with neither identity present in CALFW.", flush=True)


if __name__ == "__main__":
    main()
