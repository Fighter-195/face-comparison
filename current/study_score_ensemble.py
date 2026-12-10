"""Fit a score ensemble on same-dataset identities and evaluate fixed test pairs."""

import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from dataset import read_pairs, write_csv
from study_embeddings import ROOT
from study_evaluate import cosine_scores, decision, metrics, split_identity, threshold, vectors_and_indices
from study_integrity import check_metrics
from study_preprocessing_ablation import paired_scores

OUT = ROOT / "runs/verification-audit"
MODELS = ("AdaFaceIR101", "ArcFace", "EdgeFace", "SFace", "FaceNet")


def transformer_features(dataset, pairs):
    by_route = {"aligned": {}, "complete": {}}
    for suffix in ("_fit", ""):
        path = OUT / f"{dataset}_face_transformer_vectors{suffix}.npz"
        with np.load(path, allow_pickle=False) as data:
            for route, vectors in by_route.items():
                names = data[f"{route}_names"]
                if set(names) & vectors.keys():
                    raise ValueError(f"FaceTransformer partition overlap for {dataset}")
                vectors.update(zip(names, data[f"{route}_vectors"]))
    aligned = paired_scores(pairs, by_route["aligned"])
    complete = paired_scores(pairs, by_route["complete"])
    return np.column_stack((complete, np.isfinite(aligned).astype(float)))


def evaluate(dataset, with_transformer=False, permissive_only=False):
    pairs = read_pairs(ROOT / "datasets" / dataset)
    labels = np.array([r["is_same"] == "1" for r in pairs])
    a, b = (np.array([split_identity(r[k]) for r in pairs]) for k in ("image_a", "image_b"))
    fit, calibration, test = ((a == i) & (b == i) for i in range(3))
    with np.load(OUT / f"{dataset}.scores.npz", allow_pickle=False) as data:
        if not np.array_equal(data["labels"], labels):
            raise ValueError(f"Pair labels differ in {dataset}")
        aligned_models = ("SFace", "AuraFace") if permissive_only else MODELS
        aligned = np.column_stack([data[name] for name in aligned_models])
    if permissive_only:
        auxiliary = transformer_features(dataset, pairs)
        name = "SFace, AuraFace and FaceTransformer"
    else:
        raw = cosine_scores(*vectors_and_indices(OUT / f"{dataset}-raw_FaceNet.npz", pairs))
        auxiliary = raw[:, None]
        name = "Five aligned encoders plus raw FaceNet"
    if with_transformer and not permissive_only:
        auxiliary = np.column_stack((auxiliary, transformer_features(dataset, pairs)))
        name = "Five aligned encoders plus FaceNet and FaceTransformer"
    available_scores = np.isfinite(auxiliary).all(axis=1)
    usable = np.isfinite(aligned).all(axis=1) & available_scores
    fallback = ~usable & available_scores
    scores = np.full(labels.size, np.nan)
    for features, available in ((np.column_stack((aligned, auxiliary)), usable), (auxiliary, fallback)):
        train = fit & available
        scaler = StandardScaler().fit(features[train])
        model = LogisticRegression(C=1, class_weight="balanced", random_state=0)
        model.fit(scaler.transform(features[train]), labels[train])
        scores[available] = model.decision_function(scaler.transform(features[available]))
    eligible = calibration & np.isfinite(scores)
    cutoff = threshold(scores[eligible], labels[eligible])
    predictions = decision(scores[test], cutoff)
    row = dict(dataset=dataset, model=name,
               cutoff=cutoff, **metrics(labels[test], predictions, scores[test]))
    check_metrics(row, labels[test], predictions, scores[test])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--with-transformer", action="store_true")
    group.add_argument("--permissive-only", action="store_true")
    args = parser.parse_args()
    datasets = ("XQLFW",) if args.with_transformer or args.permissive_only else ("CALFW", "XQLFW")
    results = [evaluate(dataset, args.with_transformer, args.permissive_only) for dataset in datasets]
    if args.permissive_only:
        output = "score_ensemble_permissive.csv"
    elif args.with_transformer:
        output = "score_ensemble_transformer.csv"
    else:
        output = "score_ensemble.csv"
    write_csv(OUT / output, results)
    for row in results:
        print(row["dataset"], row["tp"] + row["tn"], row["pairs"],
              row["correct_per_attempt"], row["fp"], row["fn"], flush=True)


if __name__ == "__main__":
    main()
