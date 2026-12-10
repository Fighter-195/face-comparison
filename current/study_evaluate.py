"""Evaluate fixed face encoders and train identity-disjoint verification heads."""

import hashlib
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from torch.nn import functional as F

from dataset import image_names, image_paths, read_pairs, write_csv
from study_embeddings import DATASETS, OUT, ROOT, STUDY_MODELS
from study_policies import policy_scores





def threshold(scores, labels, max_fmr=None):
    if len(scores) != len(labels) or np.unique(labels).size != 2 or not np.isfinite(scores).all():
        raise ValueError("Calibration requires finite scores from both classes")
    fmr, tpr, cutoffs = roc_curve(labels, scores, drop_intermediate=False)
    if max_fmr is None:
        index = np.argmax(tpr - fmr)
    else:
        candidates = np.flatnonzero(fmr <= max_fmr)
        index = candidates[np.argmax(tpr[candidates])]
    return float(cutoffs[index])


def ratio(a, b):
    return float(a / b) if b else float("nan")


def metrics(labels, decisions, scores=None):
    if labels.dtype != np.bool_ or labels.shape != decisions.shape:
        raise ValueError("Expected aligned boolean labels and decisions")
    if np.isinf(decisions).any() or not np.isin(decisions[np.isfinite(decisions)], [0, 1]).all():
        raise ValueError("Expected binary finite decisions")
    scored = np.isfinite(decisions)
    actual, predicted = labels[scored], decisions[scored].astype(bool)
    tp = int((actual & predicted).sum())
    tn = int((~actual & ~predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    tpr, tnr = ratio(tp, tp + fn), ratio(tn, tn + fp)
    genuine, impostor = int(labels.sum()), int((~labels).sum())
    row = dict(
        pairs=len(labels), scored=int(scored.sum()), coverage=float(scored.mean()),
        abstain_same=int((labels & ~scored).sum()), abstain_different=int((~labels & ~scored).sum()),
        tp=tp, tn=tn, fp=fp, fn=fn, accuracy=ratio(tp+tn, len(actual)),
        correct_per_attempt=ratio(tp+tn, len(labels)), balanced_accuracy=(tpr+tnr)/2,
        genuine_pairs=genuine, impostor_pairs=impostor,
        genuine_coverage=ratio(tp+fn, genuine), impostor_coverage=ratio(tn+fp, impostor),
        balanced_correct_per_attempt=(ratio(tp, genuine)+ratio(tn, impostor))/2,
        precision=ratio(tp,tp+fp), recall=tpr, specificity=tnr,
        fmr_per_impostor_attempt=ratio(fp, (~labels).sum()),
        fnmr_or_abstain_per_genuine_attempt=ratio(fn + (labels & ~scored).sum(), labels.sum()),
        f1=ratio(2*tp,2*tp+fp+fn), fmr=ratio(fp,fp+tn), fnmr=ratio(fn,fn+tp),
    )
    if scores is None or np.unique(actual).size != 2:
        return dict(row, roc_auc=float("nan"), average_precision=float("nan"), eer=float("nan"))
    scores = scores[scored]
    if not np.isfinite(scores).all():
        raise ValueError("Decision exists for a non-finite score")
    fmr, tpr, _ = roc_curve(actual, scores, drop_intermediate=False)
    fnmr = 1 - tpr
    eer = np.interp(0, fmr - fnmr, (fmr + fnmr) / 2)
    return dict(row, roc_auc=roc_auc_score(actual, scores),
                average_precision=average_precision_score(actual, scores), eer=eer)


def decision(scores, cutoff):
    return np.where(np.isfinite(scores), scores >= cutoff, np.nan)


def identity(name):
    return Path(name).stem.rsplit("_", 1)[0]


def split_identity(name):
    person = identity(name)
    bucket = int.from_bytes(hashlib.sha256(f"study-2026:{person}".encode()).digest()[:4], "big") % 100
    return 0 if bucket < 55 else 1 if bucket < 75 else 2


def vectors_and_indices(file, pairs):
    with np.load(file, allow_pickle=False) as data:
        vectors = data["embeddings"]
        names = {name: i for i, name in enumerate(data["names"])}
        if len(names) != len(vectors) or len(names) != data["names"].size:
            raise ValueError(f"Duplicate names or inconsistent cache shape: {file}")
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
            raise ValueError(f"Invalid embedding norms: {file}")
    a, b = (np.array([names.get(pair[key], -1) for pair in pairs]) for key in ("image_a", "image_b"))
    valid = (a >= 0) & (b >= 0)
    return vectors, a, b, valid


def fit_head(vectors, a, b, fit, labels):
    """Fine-tune a diagonal embedding metric with the encoder frozen."""
    torch.manual_seed(52)
    first = torch.from_numpy(vectors[a[fit]])
    second = torch.from_numpy(vectors[b[fit]])
    target = torch.from_numpy(labels[fit].astype(np.float32))
    weights = torch.zeros(vectors.shape[1], requires_grad=True)
    optimizer = torch.optim.Adam([weights], lr=0.02)
    positive_weight = (1-target.mean()) / target.mean()
    for _ in range(60):
        optimizer.zero_grad()
        scale = weights.exp()
        cosine = (F.normalize(first*scale) * F.normalize(second*scale)).sum(dim=1)
        loss = F.binary_cross_entropy_with_logits(12*(cosine-0.35), target, pos_weight=positive_weight)
        loss = loss + 0.2*weights.square().mean()
        loss.backward()
        optimizer.step()
    return weights.detach().exp().numpy()


def cosine_scores(vectors, a, b, valid):
    scores = np.full(len(a), np.nan)
    scores[valid] = np.clip(np.einsum("ij,ij->i", vectors[a[valid]], vectors[b[valid]]), -1, 1)
    return scores


def load_saved_scores(file, pairs):
    import csv

    with file.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = ("pair_id", "fold_id", "is_same", "image_a", "image_b")
    if len(rows) != len(pairs) or any(any(row[k] != pair[k] for k in keys) for row, pair in zip(rows, pairs)):
        raise ValueError(f"Pair metadata differs: {file}")
    return np.array([float(row["score"]) if row["score"] else np.nan for row in rows])


def evaluate(name, dataset, rows, folds_out, splits, score_columns, evidence, models=STUDY_MODELS):
    pairs = read_pairs(ROOT / "datasets" / dataset)
    labels = np.array([p["is_same"] == "1" for p in pairs])
    if any(p["is_same"] not in ("0", "1") or bool(label) != (identity(p["image_a"]) == identity(p["image_b"]))
           for p, label in zip(pairs, labels)):
        raise ValueError(f"Invalid labels or identity parsing: {name}")
    if len({p["pair_id"] for p in pairs}) != len(pairs):
        raise ValueError(f"Duplicate pair IDs: {name}")
    folds = np.array([int(p["fold_id"]) for p in pairs])
    group_a, group_b = (np.array([split_identity(p[key]) for p in pairs]) for key in ("image_a", "image_b"))
    partition = [((group_a == i) & (group_b == i)) for i in range(3)]
    for label, group in zip(("fit", "calibration", "test"), partition):
        splits.append(dict(dataset=name, split=label, same=int((group & labels).sum()),
                           different=int((group & ~labels).sum())))
    splits.append(dict(dataset=name, split="cross_partition_excluded",
                       same=int((labels & ~np.logical_or.reduce(partition)).sum()),
                       different=int((~labels & ~np.logical_or.reduce(partition)).sum())))
    fit, cal, test = partition
    variants = {}
    decisions_by_setting = {}
    test_info = dict(pair_ids=np.array([p["pair_id"] for p, keep in zip(pairs, test) if keep]),
                     labels=labels[test], calibration_labels=labels[cal],
                     calibration_pair_ids=np.array([p["pair_id"] for p, keep in zip(pairs, cal) if keep]))

    def record(model, variant, operating, prediction, scores=None, route=None):
        key = f"{model}|{variant}|{operating}"
        decisions_by_setting[key] = prediction[test]
        if scores is not None:
            test_info[f"score|{key}"] = scores[test]
            test_info[f"calibration_score|{key}"] = scores[cal]
        test_info[f"calibration_decision|{key}"] = prediction[cal]
        if route is not None:
            test_info[f"route|{key}"] = route[test]
    folder = ROOT / "datasets" / dataset
    expected = image_paths(folder, ROOT / "runs" / DATASETS[name][1], "detected", pairs)
    if len(pairs) != 6000 or any((sum(labels[folds == fold]), sum(~labels[folds == fold])) != (300, 300)
                                 for fold in range(1, 11)):
        raise ValueError(f"Invalid pair protocol: {name}")
    for model in models:
        file = OUT / f"{name}_{model}.npz"
        with np.load(file, allow_pickle=False) as cache:
            if set(cache["names"]) != expected.keys():
                raise ValueError(f"Cache membership differs from detection manifest: {file}")
        vectors, a, b, valid = vectors_and_indices(file, pairs)
        scores = cosine_scores(vectors, a, b, valid)
        scale = fit_head(vectors, a, b, fit & valid, labels)
        (OUT / "heads").mkdir(exist_ok=True)
        np.save(OUT / "heads" / f"{name}_{model}.npy", scale, allow_pickle=False)
        tuned = vectors * scale
        tuned /= np.linalg.norm(tuned, axis=1, keepdims=True)
        adapted = cosine_scores(tuned, a, b, valid)
        variants[model] = scores
        score_columns[name][model] = (labels, scores, folds)

        for operating, cap in (("balanced", None), ("fmr_1pct", 0.01)):
            predictions = np.full(len(pairs), np.nan)
            for fold in np.unique(folds):
                held = folds == fold
                calibrate = ~held & valid
                t = threshold(scores[calibrate], labels[calibrate], cap)
                predictions[held] = decision(scores[held], t)
                folds_out.append(dict(dataset=name, model=model, operating=operating, fold=fold,
                                      threshold=t, **metrics(labels[held], predictions[held], scores[held])))
            rows.append(dict(dataset=name, model=model, protocol="published_pair_folds", variant="frozen",
                             operating=operating, head_parameters=0, threshold=float("nan"),
                             **metrics(labels, predictions, scores)))

        for variant, value in (("frozen", scores), ("trained_embedding_head", adapted)):
            for operating, cap in (("balanced", None), ("fmr_1pct", 0.01)):
                t = threshold(value[cal & valid], labels[cal & valid], cap)
                prediction = decision(value, t)
                record(model, variant, operating, prediction, value)
                rows.append(dict(dataset=name, model=model, protocol="identity_disjoint",
                                 variant=variant, operating=operating,
                                 head_parameters=0 if variant == "frozen" else len(scale), threshold=t,
                                 calibration_fmr=metrics(labels[cal], prediction[cal])["fmr"],
                                 **metrics(labels[test], prediction[test], value[test])))

    raw_file = OUT / f"{name}-raw_FaceNet.npz"
    if raw_file.is_file():
        raw = cosine_scores(*vectors_and_indices(raw_file, pairs))
    elif name == "CALFW":
        raw = load_saved_scores(ROOT / "runs/CALFW-ir101-edgeface-fallback-cuda/raw_FaceNet.csv", pairs)
    else:
        raw = cosine_scores(*vectors_and_indices(OUT / "XQLFW-raw_FaceNet.npz", pairs))

    policies = [
        ("AdaFaceIR101 + FaceNet fallback", "AdaFaceIR101", "FaceNet", 0),
        ("AdaFaceIR101 + EdgeFace review + FaceNet fallback", "AdaFaceIR101", "EdgeFace", 0.02),
        ("AuraFace + SFace review", "AuraFace", "SFace", 0.03),
    ]
    for policy, primary, secondary, band in policies:
        if primary not in variants or secondary not in variants:
            continue
        x = variants[primary]
        if band:
            y = variants[secondary]
        else:
            y = raw
        for operating, cap in (("balanced", None), ("fmr_1pct", 0.01)):
            px = cal & np.isfinite(x)
            tx = threshold(x[px], labels[px], cap)
            route = ~np.isfinite(x)
            if band:
                route |= (np.abs(x - tx) < band) & np.isfinite(y)
            py = cal & route & np.isfinite(y)
            if secondary == "EdgeFace":
                py &= np.isfinite(x)
            if np.unique(labels[py]).size < 2:
                py = cal & np.isfinite(y)
            ty = threshold(y[py], labels[py], cap)
            raw_cutoff = ""
            pred = np.where(route, decision(y, ty), decision(x, tx))
            if secondary == "EdgeFace":
                eligible = cal & ~np.isfinite(x) & np.isfinite(raw)
                labels_for_fallback = labels[eligible]
                if np.unique(labels_for_fallback).size < 2:
                    eligible = cal & np.isfinite(raw)
                raw_cutoff = threshold(raw[eligible], labels[eligible], cap)
                pred = np.where(~np.isfinite(x), decision(raw, raw_cutoff), pred)
            actual_route = np.full(len(x), "abstain", dtype="U16")
            actual_route[np.isfinite(pred) & ~route] = "primary"
            actual_route[np.isfinite(pred) & route & np.isfinite(x)] = "review"
            actual_route[np.isfinite(pred) & ~np.isfinite(x)] = (
                "raw_fallback" if secondary in ("FaceNet", "EdgeFace") else "secondary")
            record(policy, "cascade", operating, pred, route=actual_route)
            rows.append(dict(dataset=name, model=policy, protocol="identity_disjoint", variant="cascade",
                             operating=operating, head_parameters=0, threshold=tx,
                             **metrics(labels[test], pred[test]), secondary_threshold=ty,
                             secondary_routed=int((test & np.isin(actual_route, ["review", "secondary"])).sum()), fallback_threshold=raw_cutoff,
                             calibration_fmr=metrics(labels[cal], pred[cal])["fmr"],
                             raw_fallback_count=int((test & (actual_route == "raw_fallback")).sum())))


    for policy, score, route in policy_scores(variants, raw, fit, labels, threshold):
        available = cal & np.isfinite(score)
        for operating, cap in (("balanced", None), ("fmr_1pct", 0.01)):
            cutoff = threshold(score[available], labels[available], cap)
            pred = decision(score, cutoff)
            calibration_fmr = metrics(labels[cal], pred[cal])["fmr"]
            if cap is not None and calibration_fmr > cap:
                raise AssertionError("Global cutoff exceeded its calibration FMR cap")
            record(policy, "global_calibration", operating, pred, score, route)
            rows.append(dict(dataset=name, model=policy, protocol="identity_disjoint",
                             variant="global_calibration", operating=operating, head_parameters=0,
                             threshold=cutoff, calibration_fmr=calibration_fmr,
                             secondary_routed=int((test & (route == "review")).sum()),
                             raw_fallback_count=int((test & (route == "raw_fallback")).sum()),
                             **metrics(labels[test], pred[test], score[test])))
    evidence[name] = (test_info, decisions_by_setting)


def main():
    torch.set_num_threads(4)
    rows, folds, splits = [], [], []
    columns = defaultdict(dict)
    evidence = {}
    required = [OUT / f"{name}_{model}.npz" for name in DATASETS for model in STUDY_MODELS]
    required.append(OUT / "XQLFW-raw_FaceNet.npz")
    unavailable = [file.name for file in required if not file.is_file()]
    if unavailable:
        raise FileNotFoundError(f"Missing embedding caches: {unavailable}")
    for name, (folder, _) in DATASETS.items():
        evaluate(name, folder, rows, folds, splits, columns, evidence)
    if not rows:
        raise ValueError("No cached embeddings. Run study_embeddings.py first.")
    for row in rows:
        row.setdefault("calibration_fmr", "")
        row.setdefault("secondary_threshold", "")
        row.setdefault("secondary_routed", "")
        row.setdefault("fallback_threshold", "")
        row.setdefault("raw_fallback_count", "")
    for name, (info, predictions) in evidence.items():
        np.savez_compressed(OUT / f"{name}.heldout.npz", **info,
                            **{f"decision|{key}": value for key, value in predictions.items()})
    write_csv(OUT / "metrics.csv", rows)
    write_csv(OUT / "fold_metrics.csv", folds)
    write_csv(OUT / "partitions.csv", splits)
    for name, models in columns.items():
        first = next(iter(models.values()))
        np.savez(OUT / f"{name}.scores.npz", labels=first[0], folds=first[2],
                 **{model: data[1] for model, data in models.items()})
    all_pairs = {name: read_pairs(ROOT / "datasets" / folder) for name, (folder, _) in DATASETS.items()}
    identities = {name: {identity(image) for image in image_names(pairs)} for name, pairs in all_pairs.items()}
    shared = identities["CALFW"] & identities["XQLFW"]
    audit = [dict(dataset=name, images=len(image_names(pairs)), identities=len(identities[name]),
                  shared_identities=len(shared),
                  pairs_without_shared_identity=sum(not any(identity(p[key]) in shared
                                                           for key in ("image_a", "image_b")) for p in pairs))
             for name, pairs in all_pairs.items()]
    write_csv(OUT / "dataset_audit.csv", audit)
    transfers = []
    for source in columns:
        for target in columns.keys() - {source}:
            independent = np.array([all(identity(pair[key]) not in identities[source]
                                        for key in ("image_a", "image_b"))
                                    for pair in all_pairs[target]])
            for model in sorted(columns[source].keys() & columns[target].keys()):
                source_labels, source_scores, _ = columns[source][model]
                target_labels, target_scores, _ = columns[target][model]
                valid = np.isfinite(source_scores)
                for operating, cap in (("balanced", None), ("fmr_1pct", 0.01)):
                    cutoff = threshold(source_scores[valid], source_labels[valid], cap)
                    for subset, keep in (("all_pairs", np.ones(len(target_labels), dtype=bool)),
                                         ("identities_absent_from_source", independent)):
                        if np.unique(target_labels[keep & np.isfinite(target_scores)]).size < 2:
                            continue
                        transfers.append(dict(calibration_dataset=source, test_dataset=target,
                                              model=model, operating=operating, subset=subset, threshold=cutoff,
                                              **metrics(target_labels[keep], decision(target_scores[keep], cutoff),
                                                        target_scores[keep])))
    if transfers:
        write_csv(OUT / "cross_dataset.csv", transfers)


if __name__ == "__main__":
    main()
