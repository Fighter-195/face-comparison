"""Independently audit benchmark data, decisions, and prior-score reproducibility."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from dataset import image_names, read_pairs, write_csv
from study_embeddings import DATASETS, OUT, ROOT
from study_evaluate import cosine_scores, identity, split_identity, threshold, vectors_and_indices


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def same_number(actual, expected):
    if not np.isclose(float(actual), expected, equal_nan=True, atol=1e-10, rtol=1e-10):
        raise AssertionError((actual, expected))


def divide(a, b):
    return a / b if b else np.nan


def check_metrics(row, labels, decision, scores=None):
    keep = np.isfinite(decision)
    truth, result = labels[keep], decision[keep].astype(bool)
    tn, fp, fn, tp = confusion_matrix(truth, result, labels=[False, True]).ravel()
    counts = dict(tp=tp, tn=tn, fp=fp, fn=fn, scored=keep.sum(), pairs=len(labels),
                  abstain_same=(labels & ~keep).sum(), abstain_different=(~labels & ~keep).sum())
    rates = dict(
        accuracy=divide(tp + tn, keep.sum()), correct_per_attempt=divide(tp + tn, len(labels)),
        coverage=divide(keep.sum(), len(labels)), precision=divide(tp, tp + fp), recall=divide(tp, tp + fn),
        specificity=divide(tn, tn + fp), f1=divide(tp, tp + (fp + fn) / 2),
        fmr=divide(fp, fp + tn), fnmr=divide(fn, fn + tp),
        balanced_accuracy=(divide(tp, tp + fn) + divide(tn, tn + fp)) / 2,
        fmr_per_impostor_attempt=divide(fp, (~labels).sum()),
        fnmr_or_abstain_per_genuine_attempt=divide(labels.sum() - tp, labels.sum()),
    )
    # Older archived transfer exports predate these additional denominators.
    if "genuine_pairs" in row:
        g, i = labels.sum(), (~labels).sum()
        counts.update(genuine_pairs=g, impostor_pairs=i)
        rates.update(genuine_coverage=divide(tp + fn, g), impostor_coverage=divide(tn + fp, i),
                     balanced_correct_per_attempt=(divide(tp, g) + divide(tn, i)) / 2)
    if scores is not None and np.unique(truth).size == 2:
        rates.update(roc_auc=roc_auc_score(truth, scores[keep]),
                     average_precision=average_precision_score(truth, scores[keep]))
        values = np.r_[np.inf, np.unique(scores[keep])[::-1]]
        accepted = scores[keep, None] >= values
        x = accepted[~truth].mean(axis=0)
        y = 1 - accepted[truth].mean(axis=0)
        crossing = np.flatnonzero(x >= y)[0]
        if x[crossing] == y[crossing]:
            rates["eer"] = x[crossing]
        else:
            a = crossing - 1
            fraction = (y[a] - x[a]) / ((x[crossing] - x[a]) + (y[a] - y[crossing]))
            rates["eer"] = x[a] + fraction * (x[crossing] - x[a])
    for key, value in (counts | rates).items():
        try:
            same_number(row[key], value)
        except AssertionError as error:
            raise AssertionError((row["dataset"], row["model"], key, *error.args)) from error


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def independent_cutoff(scores, labels, cap):
    keep = np.isfinite(scores)
    scores, labels = scores[keep], labels[keep]
    grid = np.r_[np.inf, np.unique(scores)[::-1]]
    positive, negative = np.sort(scores[labels]), np.sort(scores[~labels])
    tpr = (len(positive) - np.searchsorted(positive, grid, side="left")) / len(positive)
    fmr = (len(negative) - np.searchsorted(negative, grid, side="left")) / len(negative)
    utility = tpr - fmr if cap is None else np.where(fmr <= cap, tpr, -np.inf)
    return grid[np.argmax(utility)]


def verify_threshold():
    scores = np.array([.1, .2, .2, .4, .4, .6, .8])
    labels = np.array([False, False, True, True, False, True, False])
    for cap in (None, 0.01, 0.25, 0.50):
        candidates = np.r_[np.inf, np.unique(scores)[::-1]]
        accepted = scores[:, None] >= candidates
        positives = accepted[labels].mean(axis=0)
        negatives = accepted[~labels].mean(axis=0)
        merit = positives - negatives if cap is None else np.where(negatives <= cap, positives, -np.inf)
        same_number(threshold(scores, labels, cap), candidates[merit.argmax()])


def verify_xqlfw_protocol(folder, pairs):
    _, *original = (folder / "xqlfw_pairs.txt").read_text().splitlines()
    records = []
    for index, row in enumerate(original):
        fields = row.split()
        left = f"{fields[0]}_{int(fields[1]):04}.jpg"
        same = len(fields) == 3
        right = f"{fields[0] if same else fields[2]}_{int(fields[-1]):04}.jpg"
        records.append((str(index), str(index // 600 + 1), str(int(same)), left, right))
    expected = [(row["pair_id"], row["fold_id"], row["is_same"], row["image_a"], row["image_b"])
                for row in pairs]
    if records != expected:
        raise AssertionError("XQLFW official pair list differs")
    with ZipFile(folder / "xqlfw.zip") as archive:
        names = set(image_names(pairs))
        members = {Path(name).name: name for name in archive.namelist() if Path(name).name in names}
        for name in sorted(names):
            if hashlib.sha256(archive.read(members[name])).hexdigest() != digest(folder / "raw" / name):
                raise AssertionError(f"Raw XQLFW archive mismatch: {name}")


def audit_inputs(name, dataset, prepared, pairs):
    folder = ROOT / "datasets" / dataset
    first = ROOT / "runs" / prepared
    second = OUT / f"prepare-{name}"
    originals = read_csv(first / "detections.csv")
    rerun = read_csv(second / "detections.csv")
    if originals != rerun:
        raise AssertionError(f"{name} detection manifests differ")
    byte_differences = 0
    pixel_differences = 0
    max_delta = 0
    max_mean_delta = 0.0
    for row in rerun:
        if row["status"] != "ok":
            continue
        crop = Path(row["image"]).with_suffix(".png")
        a, b = first / "crops" / crop, second / "crops" / crop
        if digest(a) == digest(b):
            continue
        byte_differences += 1
        original, rebuilt = cv2.imread(str(a)), cv2.imread(str(b))
        if original is None or rebuilt is None or original.shape != rebuilt.shape:
            raise ValueError(f"Incompatible crop images: {a}, {b}")
        delta = np.abs(original.astype(np.int16) - rebuilt)
        pixel_differences += bool(np.any(delta))
        max_delta = max(max_delta, int(delta.max()))
        max_mean_delta = max(max_mean_delta, float(delta.mean()))
    if name == "XQLFW":
        verify_xqlfw_protocol(folder, pairs)
    else:
        mirror = OUT / "CALFW-mirror-pairs.csv"
        if mirror.is_file():
            columns = ("pair_id", "fold_id", "is_same", "image_a", "image_b")
            mirror_pairs = read_csv(mirror)
            assert len(mirror_pairs) == len(pairs)
            assert all(all(a[key] == b[key] for key in columns) for a, b in zip(mirror_pairs, pairs))
    identities = {identity(name) for name in image_names(pairs)}
    buckets = [{person for person in identities if split_identity(person + "_0001.jpg") == i}
               for i in range(3)]
    assert len(set.union(*buckets)) == sum(map(len, buckets))
    contents = {}
    cross_split = Counter()
    for image in image_names(pairs):
        key = digest(folder / "raw" / image)
        if key in contents and split_identity(contents[key]) != split_identity(image):
            cross_split[key] += 1
        contents.setdefault(key, image)
    return dict(dataset=name, verified_crops=sum(row["status"] == "ok" for row in rerun),
                pair_protocol_sha256=digest(folder / "pairs.csv"), identities=len(identities),
                unique_raw_image_hashes=len(contents), cross_split_duplicate_groups=len(cross_split),
                crop_file_differences=byte_differences, crop_pixel_differences=pixel_differences,
                max_channel_delta=max_delta, max_image_mean_channel_delta=max_mean_delta)


def check_evidence(name, pairs, metrics_rows, fold_rows, review_intervals=None):
    identities = [(identity(p["image_a"]), identity(p["image_b"])) for p in pairs]
    test = np.array([split_identity(p["image_a"]) == split_identity(p["image_b"]) == 2 for p in pairs])
    labels = np.array([p["is_same"] == "1" for p in pairs])
    folds = np.array([int(p["fold_id"]) for p in pairs])
    old = ROOT / "runs/verification-study" / f"{name}.scores.npz"
    reproduction, intervals = [], []
    with np.load(OUT / f"{name}.scores.npz") as full, np.load(old) as prior, np.load(OUT / f"{name}.heldout.npz") as hold:
        assert np.array_equal(full["labels"], labels) and np.array_equal(full["folds"], folds)
        assert np.array_equal(hold["labels"], labels[test])
        assert hold["pair_ids"].tolist() == [p["pair_id"] for p, keep in zip(pairs, test) if keep]
        for model in sorted(set(full.files) & set(prior.files) - {"labels", "folds"}):
            first, rerun = prior[model], full[model]
            assert np.array_equal(np.isfinite(first), np.isfinite(rerun))
            error = np.abs(first - rerun)
            reproduction.append(dict(dataset=name, model=model, scored=int(np.isfinite(first).sum()),
                                     max_absolute_score_delta=float(np.nanmax(error)),
                                     mean_absolute_score_delta=float(np.nanmean(error)),
                                     outside_1e4_tolerance=int(np.sum(error > 1e-4))))
        pooled = {}
        for row in fold_rows:
            subset = folds == int(row["fold"])
            full_scores = full[row["model"]]
            cap = None if row["operating"] == "balanced" else .01
            same_number(row["threshold"], independent_cutoff(full_scores[~subset], labels[~subset], cap))
            scores = full_scores[subset]
            decisions = np.where(np.isfinite(scores), scores >= float(row["threshold"]), np.nan)
            check_metrics(row, labels[subset], decisions, scores)
            key = row["model"], row["operating"]
            pooled.setdefault(key, np.full(len(pairs), np.nan))[subset] = decisions
        for row in metrics_rows:
            if row["protocol"] == "published_pair_folds":
                check_metrics(row, labels, pooled[row["model"], row["operating"]], full[row["model"]])
        names = [pair for pair, keep in zip(identities, test) if keep]
        _, index = np.unique(names, return_inverse=True)
        first, second = index.reshape(-1, 2).T
        replicates = np.random.default_rng(2048).poisson(1, size=(2000, int(index.max()) + 1))
        weights = replicates[:, first] * np.where(first == second, 1, replicates[:, second])
        baseline = hold["decision|AdaFaceIR101|frozen|balanced"] == labels[test]
        if review_intervals is not None:
            fallback = hold["decision|AdaFaceIR101 + FaceNet fallback|cascade|balanced"] == labels[test]
            review = hold["decision|AdaFaceIR101 + EdgeFace review + FaceNet fallback|cascade|balanced"] == labels[test]
            change = review.astype(float) - fallback
            boot = weights @ change / weights.sum(axis=1)
            low, high = np.nanquantile(boot, [.025, .975])
            review_intervals.append(dict(dataset=name, improvement_pp=100*change.mean(),
                                         approximate_lo_pp=100*low, approximate_hi_pp=100*high))
        for row in metrics_rows:
            if row["protocol"] != "identity_disjoint":
                continue
            key = "|".join(row[k] for k in ("model", "variant", "operating"))
            pred = hold[f"decision|{key}"]
            score = hold[f"score|{key}"] if f"score|{key}" in hold else None
            if score is not None:
                expected = np.where(np.isfinite(score), score >= float(row["threshold"]), np.nan)
                np.testing.assert_array_equal(pred, expected)
            if f"calibration_decision|{key}" in hold:
                cal_labels = hold["calibration_labels"]
                cal_pred = hold[f"calibration_decision|{key}"]
                negatives = ~cal_labels & np.isfinite(cal_pred)
                same_number(row["calibration_fmr"], divide((cal_pred[negatives] == 1).sum(), negatives.sum()))
                if score is not None:
                    cal_score = hold[f"calibration_score|{key}"]
                    cap = None if row["operating"] == "balanced" else .01
                    same_number(row["threshold"], independent_cutoff(cal_score, cal_labels, cap))
                if f"route|{key}" in hold:
                    route = hold[f"route|{key}"]
                    same_number(row["raw_fallback_count"], (route == "raw_fallback").sum())
                    same_number(row["secondary_routed"], np.isin(route, ["review", "secondary"]).sum())
            check_metrics(row, labels[test], pred, score)
            correct = pred == labels[test]
            estimates = weights @ (correct.astype(float) - baseline.astype(float)) / weights.sum(axis=1)
            low, high = np.nanquantile(estimates, [.025, .975])
            intervals.append(dict(dataset=name, model=row["model"], variant=row["variant"],
                                  operating=row["operating"], baseline="AdaFaceIR101 frozen balanced",
                                  delta_pp=100 * (correct.mean() - baseline.mean()),
                                  approximate_lo_pp=100*low, approximate_hi_pp=100*high))
    return reproduction, intervals


def main():
    verify_threshold()
    metrics = read_csv(OUT / "metrics.csv")
    folds = read_csv(OUT / "fold_metrics.csv")
    reports, replicate_scores, intervals, review_intervals = [], [], [], []
    for name, (dataset, prepared) in DATASETS.items():
        pairs = read_pairs(ROOT / "datasets" / dataset)
        reports.append(audit_inputs(name, dataset, prepared, pairs))
        replicate, confidence = check_evidence(
            name, pairs, [r for r in metrics if r["dataset"] == name],
            [r for r in folds if r["dataset"] == name], review_intervals,
        )
        replicate_scores.extend(replicate)
        intervals.extend(confidence)
    sensitivity = OUT / "crop-sensitivity_CALFW_AdaFaceIR101.npz"
    if sensitivity.is_file():
        pairs = read_pairs(ROOT / "datasets/CALFW")
        test = np.array([split_identity(r["image_a"]) == split_identity(r["image_b"]) == 2 for r in pairs])
        ref = cosine_scores(*vectors_and_indices(OUT / "CALFW_AdaFaceIR101.npz", pairs))
        rerun = cosine_scores(*vectors_and_indices(sensitivity, pairs))
        assert np.array_equal(np.isfinite(ref), np.isfinite(rerun))
        cutoff = next(float(r["threshold"]) for r in metrics
                      if (r["dataset"], r["model"], r["variant"], r["operating"], r["protocol"]) ==
                      ("CALFW", "AdaFaceIR101", "frozen", "balanced", "identity_disjoint"))
        write_csv(OUT / "crop_sensitivity.csv", [dict(
            max_cosine_change=float(np.nanmax(np.abs(ref-rerun))),
            test_scored_pairs=int(np.sum(test & np.isfinite(ref))),
            changed_test_decisions=int(np.sum(test & ((ref >= cutoff) != (rerun >= cutoff)))),
        )])
    write_csv(OUT / "reproduction_deltas.csv", replicate_scores)
    write_csv(OUT / "paired_identity_bootstrap.csv", intervals)
    write_csv(OUT / "paired_review_increment.csv", review_intervals)
    inputs = sorted(path for path in OUT.glob("*.npz") if path.is_file())
    inputs += sorted(ROOT.glob("current/study*.py"))
    inputs += sorted((ROOT / "current/recognizers").glob("*.py"))
    (OUT / "integrity_audit.json").write_text(json.dumps(
        {"datasets": reports, "sha256": {str(p.relative_to(ROOT)): digest(p) for p in inputs}}, indent=2))
    print(f"Checked {len(folds)} fold rows, {len(intervals)} held-out settings and {len(replicate_scores)} cache reproductions")


if __name__ == "__main__":
    main()
