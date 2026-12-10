"""Verify the fixed-cutoff comparison and generate the first-read mentor report."""

import csv
import json
import math
import os
from statistics import median
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark_local_api import percentile95
from dataset import read_pairs
from study_evaluate import identity
from study_embeddings import ROOT, STUDY_MODELS
from study_policies import POLICIES
from study_integrity import check_metrics
from study_report import table

OUT = Path(os.environ.get("FACE_STUDY_OUT", ROOT / "runs/verification-audit")).resolve()
LINK = Path(os.path.relpath(OUT, ROOT / "reports")).as_posix() + "/"


def read(name):
    with (OUT / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def percent(value):
    value = float(value)
    return f"{100*value:.2f}%" if math.isfinite(value) else "n/a"


def title(row):
    suffix = " + fitted head" if row["variant"] in ("CALFW_fitted_head", "trained_embedding_head") else ""
    return row["model"] + suffix


def validate(rows):
    model_names = set(STUDY_MODELS)
    expected = {(name, variant) for name in model_names
                for variant in ("frozen", "CALFW_fitted_head")}
    expected |= {(name, "fixed_policy") for name, primary, secondary, _, _ in POLICIES
                 if primary in model_names and (secondary is None or secondary in model_names)}
    expected.add(("IR-101 + raw FaceNet fallback", "fixed_policy"))
    keys = {(r["model"], r["variant"], r["operating"], r["cohort"]) for r in rows}
    assert len(keys) == len(rows)
    assert keys == {(name, variant, operating, cohort) for name, variant in expected
                    for operating in ("balanced", "fmr_1pct")
                    for cohort in ("all_XQLFW_pairs", "XQLFW_identities_absent_from_CALFW")}
    with np.load(OUT / "fixed_CALFW_to_XQLFW_evidence.npz") as data:
        labels = data["target_labels"]
        calfw = read_pairs(ROOT / "datasets/CALFW")
        xqlfw = read_pairs(ROOT / "datasets/XQLFW")
        keys = ("image_a", "image_b")
        identities = {identity(pair[key]) for pair in calfw for key in keys}
        expected_subset = [all(identity(pair[key]) not in identities for key in keys) for pair in xqlfw]
        np.testing.assert_array_equal(data["target_no_source_identity"], expected_subset)
        np.testing.assert_array_equal(data["target_pair_ids"], [pair["pair_id"] for pair in xqlfw])
        np.testing.assert_array_equal(labels, [pair["is_same"] == "1" for pair in xqlfw])
        subsets = {"all_XQLFW_pairs": np.ones(len(labels), dtype=bool),
                   "XQLFW_identities_absent_from_CALFW": data["target_no_source_identity"]}
        cutoffs = {}
        for row in rows:
            key = "|".join(row[k] for k in ("model", "variant", "operating"))
            cut = float(row["cutoff"])
            assert cutoffs.setdefault(key, cut) == cut
            score = data["score|" + key]
            actual = data["decision|" + key]
            np.testing.assert_array_equal(actual, np.where(np.isfinite(score), score >= cut, np.nan))
            mask = subsets[row["cohort"]]
            check_metrics(dict(row, dataset="XQLFW"), labels[mask], actual[mask], score[mask])
            if row["operating"] == "fmr_1pct":
                assert float(row["calibration_fmr"]) <= .01
        return int(labels[subsets["XQLFW_identities_absent_from_CALFW"]].sum())


def plot(rows):
    ordered = sorted(rows, key=lambda r: float(r["correct_per_attempt"]))
    names = [title(r) for r in ordered]
    y = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(10, 9))
    correct = [100*float(r["correct_per_attempt"]) for r in ordered]
    coverage = [100*float(r["coverage"]) for r in ordered]
    ax.hlines(y, correct, coverage, color="#b8b8b8")
    ax.scatter(correct, y, label="Correct per attempt", color="#1c6388")
    ax.scatter(coverage, y, label="Pair coverage", color="#ad492a")
    ax.axvline(95, color="#5d5956", linestyle="--", label="95% target")
    ax.set(yticks=y, yticklabels=names, xlim=(20, 103), xlabel="Percent of test pairs",
           title="Fixed CALFW cutoffs on XQLFW identities absent from CALFW")
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "fixed-transfer-coverage.png", dpi=165)
    plt.close(fig)


def http_results(lines):
    responses = read("api_http_requests.csv")
    bursts = read("api_http_bursts.csv")
    config = json.loads((ROOT / "current/local_api_calibration.json").read_text(encoding="utf-8"))
    expected_models = {"AdaFaceIR101": "AdaFaceIR101", "FaceNet": "FaceNet raw-image fallback"}
    for row in responses:
        route = row["configuration"]
        cutoff = float(row["cutoff_score"])
        score = float(row["similarity_score"])
        verdict = "SAME_PERSON" if score >= cutoff else "DIFFERENT_PERSON"
        if (row["status"] != "200" or row["model"] != expected_models[route]
                or cutoff != config[route] or not -1 <= score <= 1 or verdict != row["verdict"]):
            raise ValueError(f"Archived HTTP response disagrees with its route or cutoff: {row}")
    widths = (1, 2, 4, 8, 16)
    routes = (("AdaFaceIR101", "IR-101 aligned route", "#236690"),
              ("FaceNet", "FaceNet raw fallback", "#aa432e"))
    results = []
    fig, axis = plt.subplots(figsize=(8, 4.6))
    for key, name, color in routes:
        tail = []
        service = []
        for width in widths:
            requests = [r for r in responses if r["configuration"] == key and int(r["burst_requests"]) == width]
            samples = [r for r in bursts if r["configuration"] == key and int(r["burst_requests"]) == width]
            assert len(samples) == 4 and len(requests) == 4 * width
            assert all(r["status"] == "200" for r in requests)
            p50 = median(float(r["processing_ms"]) for r in requests)
            p95 = percentile95([float(r["client_ms"]) for r in requests])
            throughput = median(float(r["throughput_per_second"]) for r in samples)
            service.append(p50)
            tail.append(p95)
            results.append((name, width, len(requests), f"{p50:.1f}", f"{p95:.1f}", f"{throughput:.2f}"))
        axis.plot(widths, tail, "o-", color=color, label=f"{name}, client p95")
        axis.plot(widths, service, "s--", color=color, alpha=.7, label=f"{name}, server p50")
    axis.set(xlabel="Requests sent together", ylabel="Elapsed time (ms)", xticks=widths,
             title="Local API latency under concurrent uploads", ylim=(0, None))
    axis.grid(alpha=.2)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "api-http-concurrency.png", dpi=165)
    plt.close(fig)
    lines.extend(["### Local API latency and concurrency", "",
                  "The API uses YuNet and five-point alignment before AdaFace IR-101. It uses "
                  "FaceNet center crops when either image fails the single-face check. "
                  "The running app uses fixed cosine cutoffs 0.227061 for IR-101 and 0.388154 for "
                  "FaceNet. The localhost rerun checked the route, cutoff and verdict in all "
                  "248 successful requests. The server had one worker with a shared model lock. "
                  "The steady processing median measures server work after the lock. Client p95 "
                  "includes upload, waiting, server processing and the response. Each row uses four bursts. "
                  "One warm-up request per route precedes the recorded bursts. Each route repeats one "
                  "representative pair, so these figures describe the stated workload.",
                  "", f"![Local API concurrency]({LINK}api-http-concurrency.png)", ""])
    table(lines, ("Route", "Concurrent requests", "Measured requests", "Server p50 (ms)",
                  "Client p95 (ms)", "Median req/s"), results)


def main():
    rows = read("fixed_CALFW_to_XQLFW.csv")
    genuine = validate(rows)
    plot([r for r in rows if r["cohort"] == "XQLFW_identities_absent_from_CALFW"
          and r["operating"] == "balanced"])
    held = [r for r in read("metrics.csv") if r["protocol"] == "identity_disjoint"]
    best_by_dataset = {
        dataset: max((r for r in held if r["dataset"] == dataset and r["operating"] == "balanced"),
                     key=lambda r: float(r["correct_per_attempt"]))
        for dataset in ("CALFW", "XQLFW")
    }
    lines = [
        "# Face verification project and benchmark",
        "",
        "## Executive summary",
        "",
        "This project built a CPU face verification service, upgraded its recognizer and tested seven "
        "encoders plus review and fallback policies on public age-gap and image-quality benchmarks. "
        "The service compares a submitted image with a claimed identity's reference image.",
        "",
        "The main comparison fits optional embedding heads and calibrates thresholds separately on "
        "CALFW and XQLFW. Each dataset has its own held-out test identities. The same test "
        "pairs and metric definitions apply to every configuration within a dataset.",
        "",
        *(f"**{dataset}, original comparison.** {r['model']} led at the balanced operating point with "
          f"**{percent(r['correct_per_attempt'])} accuracy** on {r['pairs']} test pairs, "
          f"{percent(r['coverage'])} coverage, {percent(r['fmr'])} FMR and {percent(r['fnmr'])} FNMR."
          for dataset, r in best_by_dataset.items()),
        "",
        "Accuracy is the fraction of all held-out pairs given a correct decision. An abstention "
        "earns zero credit. The study target is 95% by this definition. The original comparison "
        "above missed the target on both datasets. Later detector and verifier experiments appear below.",
        "",
        "## 1. From baseline to service",
        "",
        "The starting pipeline used AdaFace IR-18 WebFace4M. YuNet detects faces and the OpenCV "
        "SFace aligner uses facial landmarks to produce a standardized crop. The encoder produces "
        "an embedding, a vector representing the face. Cosine similarity compares the two unit "
        "vectors. A score at or above the calibrated cutoff produces a match.",
        "",
        "IR-101 WebFace4M replaced IR-18 as the higher-capacity encoder. The original service added "
        "FaceNet VGGFace2 center-crop fallback whenever YuNet found zero or multiple faces in either "
        "image. EdgeFace was then tested as a secondary scorer near the cutoff. The local FastAPI "
        "service exposes the decision, similarity and runtime metrics. A raw center crop can contain "
        "zero or several faces, which limits what a fallback match establishes.",
        "",
        "## 2. Evaluation practice",
        "",
        "**Biometrics.** ISO/IEC 19795-1 frames biometric testing around measured error rates and "
        "throughput, documented protocols, and the limits of applicability. NIST FRTE reports false "
        "non-match rates at specified false-match operating points. This study reports both error "
        "rates, their denominators and pair coverage. Accuracy alone can hide either false "
        "acceptances or unscored attempts. The local protocol uses these principles as guidance. "
        "[ISO/IEC 19795-1](https://www.iso.org/standard/73515.html) · "
        "[NIST FRTE 1:1](https://pages.nist.gov/frvt/html/frvt11.html)",
        "",
        "**Public benchmarks.** CALFW stresses age differences. XQLFW stresses differences in image "
        "quality. Their published pair protocols are appropriate for comparison to published scores "
        "when preprocessing, evaluation folds and metric definitions are disclosed. In the historical "
        "CALFW result, each fold used thresholds fitted on the other nine folds. "
        "[CALFW paper](https://arxiv.org/abs/1708.08197) · [XQLFW paper](https://arxiv.org/abs/2108.10290)",
        "",
        "**Performance.** Compare the models on identical inputs, hardware and thread settings. "
        "Measure startup, warm processing and service latency under stated load separately. "
        "Percentile latency and throughput depend on the workload. The local measurements below "
        "use the reported fixtures and burst pattern. "
        "[MLPerf Inference rules and scenarios](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)",
        "",
        "## 3. Models and exact checkpoints",
    ]
    final_check = OUT / "XQLFW_face_transformer_verified.csv"
    if final_check.is_file():
        result = next(r for r in read(final_check.name) if r["route"] == "total")
        accuracy = int(result["correct"]) / int(result["pairs"])
        start = lines.index("## 1. From baseline to service")
        lines[start:start] = [
            f"**XQLFW follow-up.** FaceTransformer with landmark retry and separate aligned "
            f"and raw cutoffs made **{result['correct']} correct decisions out of {result['pairs']} "
            f"({percent(accuracy)})** at full coverage. It accepted {result['fp']} impostor pairs "
            f"and missed {result['fn']} genuine matches. This is an exploratory replay on a test "
            "cohort used in earlier experiments.",
            "",
        ]
    if final_check.is_file() and (OUT / "CALFW_face_transformer_verified.csv").is_file():
        summary = []
        for dataset in ("CALFW", "XQLFW"):
            original = best_by_dataset[dataset]
            candidate = next(r for r in read(f"{dataset}_face_transformer_verified.csv")
                             if r["route"] == "total")
            summary.append((dataset, "IR-101 + EdgeFace review + FaceNet fallback",
                            f"{int(original['tp'])+int(original['tn'])}/{original['pairs']}",
                            percent(original["correct_per_attempt"]), original["fp"], original["fn"]))
            summary.append((dataset, "FaceTransformer + landmark retry + raw fallback",
                            f"{candidate['correct']}/{candidate['pairs']}",
                            percent(int(candidate["correct"])/int(candidate["pairs"])),
                            candidate["fp"], candidate["fn"]))
        start = lines.index("## 1. From baseline to service")
        comparison = ["### Final pipeline comparison", ""]
        table(comparison, ("Dataset", "Configuration", "Correct / all pairs", "Accuracy",
                           "False matches", "Missed matches"), summary)
        calfw = next(r for r in read("CALFW_face_transformer_verified.csv") if r["route"] == "total")
        comparison.extend(["The original cascade gave the highest observed accuracy on CALFW. "
                           "FaceTransformer with landmark retry gave the highest observed accuracy "
                           "on XQLFW and crossed 95% there. The final local API package uses "
                           "the FaceTransformer XQLFW settings. The earlier IR-101 and FaceNet "
                           "service supplies the historical concurrency measurements.", "",
                           f"On CALFW, all {calfw['aligned_calibration_pairs']} calibration pairs "
                           f"had aligned faces. FaceTransformer therefore used its aligned cutoff "
                           f"of {float(calfw['aligned_cutoff']):.3f} on both routes. That rule was "
                           "fixed before applying it to the six raw-route test pairs.", ""])
        lines[start:start] = comparison
    table(lines, ("Encoder", "Role or checkpoint", "Weight terms"),
          [("AdaFace IR-18", "WebFace4M baseline", "Research use"),
           ("AdaFace IR-101", "WebFace4M capacity upgrade", "Research use"),
           ("FaceNet", "InceptionResnetV1 VGGFace2 and raw fallback", "Exact weight redistribution grant unverified"),
           ("EdgeFace", "XS Gamma 0.6 compact encoder", "CC BY-NC-SA 4.0 for the matched release"),
           ("AuraFace", "AuraFace v1, ArcFace-style objective", "Apache 2.0 weight release"),
           ("SFace", "OpenCV Zoo 2021dec encoder", "Apache 2.0 model directory"),
           ("ArcFace", "InsightFace buffalo_l w600k_r50", "Noncommercial research weight terms")])
    lines.extend(["Code terms and weight terms are tracked separately. Further candidates include Idiap "
                  "HyperFace IR-50, lightweight GhostFaceNets and larger CVLFace backbones. "
                  "[AdaFace](https://github.com/mk-minchul/AdaFace) · "
                  "[EdgeFace](https://huggingface.co/Idiap/EdgeFace-XS-GAMMA) · "
                  "[AuraFace](https://huggingface.co/fal/AuraFace-v1) · "
                  "[OpenCV SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) · "
                  "[InsightFace](https://github.com/deepinsight/insightface) · "
                  "[HyperFace](https://huggingface.co/Idiap/HyperFace-50k-StyleGAN) · "
                  "[GhostFaceNets](https://github.com/HamadYA/GhostFaceNets) · "
                  "[CVLFace](https://github.com/mk-minchul/CVLface)",
                  "", "## 4. Same-dataset fitting, calibration and testing", "",
                  "Within each dataset, strip the image index from the filename to recover the "
                  "identity label. Hash `study-2026:{identity}` with SHA-256, take the first four bytes "
                  "as an unsigned big-endian integer and reduce modulo 100. Buckets 0–54 go to fit, "
                  "55–74 to calibration and 75–99 to test. Retain a pair in a partition only if both "
                  "people land in that partition. The nominal 55/20/25 shares apply to identities, "
                  "so the pair counts differ. A genuine pair has one identity, while an impostor "
                  "pair requires two identities to land in the same partition.", "",
                  "Fit the optional "
                  "diagonal embedding head using fit pairs and keep the encoder frozen. Choose "
                  "each model's cutoff once on calibration pairs. Freeze the settings and score "
                  "the test pairs. Exclude pairs that cross groups. No test identity supplies "
                  "fit or calibration pairs. This separation applies to the local study. "
                  "Potential overlap with encoder pretraining is unknown.",
                  "", "For the main comparison, choose the calibration cutoff that maximizes "
                  "genuine recall minus the false-match rate. Evaluate the unique scored calibration "
                  "cosines and the reject-all operating point. A score equal to the cutoff is accepted. "
                  "Use the highest cutoff when "
                  "candidates tie. This gives both scored classes equal weight during calibration. "
                  "Freeze the resulting configuration before measuring test accuracy. Legacy "
                  "cascades fit individual route cutoffs using this rule. Newer fused policies "
                  "fit one cutoff to the combined score.",
                  "", "## 5. Held-out results by dataset", ""])
    table(lines, ("Dataset", "Fit pairs", "Calibration pairs", "Test pairs", "Cross-group pairs"),
          [("CALFW", 2599, 724, 914, 1763), ("XQLFW", 2605, 760, 874, 1761)])
    for dataset in ("CALFW", "XQLFW"):
        lines.append(f"### {dataset}")
        selection = [r for r in held if r["dataset"] == dataset and r["operating"] == "balanced"]
        table(lines, ("Configuration", "Correct / all pairs", "Accuracy", "Coverage", "Precision",
                      "Recall", "F1", "False-match rate", "False non-match rate"),
              [(title(r), f"{int(r['tp']) + int(r['tn'])}/{r['pairs']}",
                *(percent(r[k]) for k in ("correct_per_attempt", "coverage", "precision", "recall",
                                         "f1", "fmr", "fnmr")))
               for r in sorted(selection, key=lambda r: -float(r["correct_per_attempt"]))])
        lines.extend([f"![{dataset} score distributions]({LINK}{dataset}-similarities.png)", "",
                      "The horizontal axis is cosine similarity, from −1 to 1. The vertical "
                      "axis is the percentage of scored pairs of that class in each bin. "
                      "The dashed line is the cutoff chosen on the separate calibration split. "
                      "The dotted line marks the stricter calibration setting.",
                      "", f"[{dataset} threshold sweep]({LINK}{dataset}-threshold-sweep.png) · "
                      f"[{dataset} ROC and error trade-off]({LINK}{dataset}-operating-curves.png)", ""])
    lines.extend(["### How to calculate and compare the metrics", "",
                  "A genuine pair contains the same identity. An impostor pair contains two "
                  "identities. Accepting a genuine pair is a true positive (TP). Rejecting an "
                  "impostor pair is a true negative (TN). Accepting an impostor is a false positive "
                  "(FP). Rejecting a genuine pair is a false negative (FN). A pair with no decision "
                  "is an abstention. Count it by class before computing the rates."])
    table(lines, ("Metric", "Formula"),
          [("Accuracy", "(TP + TN) / all held-out pairs"),
           ("Coverage", "scored pairs / all pairs"),
           ("Precision", "TP / (TP + FP)"),
           ("Recall", "TP / (TP + FN)"),
           ("F1", "2 TP / (2 TP + FP + FN)"),
           ("FMR", "FP / (FP + TN)"),
           ("FNMR", "FN / (FN + TP)"),
           ("Specificity", "TN / (TN + FP)"),
           ("Balanced accuracy on scored pairs", "(Recall + Specificity) / 2"),
           ("Balanced correct per attempt", "Mean of TP / all genuine pairs and TN / all impostor pairs"),
           ("Genuine and impostor coverage", "Scored pairs of that class / all pairs of that class"),
           ("False matches per impostor attempt", "FP / all impostor pairs"),
           ("Missed match or abstention per genuine attempt", "(FN + genuine abstentions) / all genuine pairs"),
           ("ROC AUC", "Area under the recall-versus-FMR curve as the cutoff changes"),
           ("Average precision", "Sum of precision × increase in recall across score thresholds"),
           ("Equal-error rate", "Interpolated rate where FMR equals FNMR")])
    lines.extend(["### Worked example and ranking", "",
                  "Frozen ArcFace on XQLFW accepted 515 genuine pairs and rejected 140 impostor "
                  "pairs correctly. It had 3 false matches, 32 false non-matches and 184 "
                  "abstentions. Its accuracy is 655 / 874 = 74.94%. Its coverage is "
                  "690 / 874 = 78.95%. Its FMR is 3 / (3 + 140) = 2.10%. Precision, recall, F1, "
                  "FMR and FNMR describe decisions on scored pairs. Coverage shows how often "
                  "the system reached a decision.",
                  "", "The held-out splits contain 742 genuine and 172 impostor pairs for CALFW "
                  "and 695 genuine and 179 impostor pairs for XQLFW. Always accepting would score "
                  "100% FMR. Read accuracy alongside FMR and FNMR when comparing systems. "
                  "This is especially important when there are more genuine than impostor pairs.",
                  "", "The detailed tables give class coverage, confusion counts, specificity, "
                  "ROC AUC, average precision and interpolated equal-error rate where a continuous "
                  "score exists. Precision depends on the test class mix. Zero observed false "
                  "matches is a count on this sample. All model rankings use the same held-out "
                  "pairs within a dataset. The project used those test sets in earlier analyses, "
                  "so the rankings remain exploratory.",
                  "", f"[Technical appendix, including confusion counts and the stricter operating point]({LINK}metrics.csv)",
                  "", "### How much did EdgeFace review add?", ""])
    ablation = [
        "AdaFaceIR101", "AdaFaceIR101 + FaceNet fallback",
        "AdaFaceIR101 + EdgeFace review + FaceNet fallback",
    ]
    table(lines, ("Dataset", "Configuration", "Accuracy", "Abstentions", "False matches", "Missed matches"),
          [(dataset, r["model"], percent(r["correct_per_attempt"]),
            int(r["pairs"]) - int(r["scored"]), r["fp"], r["fn"])
           for dataset in ("CALFW", "XQLFW") for model in ablation for r in held
           if r["dataset"] == dataset and r["model"] == model and r["operating"] == "balanced"])
    lines.extend(["Fallback attempts to recover pairs that failed detection. EdgeFace review "
                  "re-scores certain pairs that already have aligned faces. On CALFW, review "
                  "reduced missed matches by three and added one false match. On XQLFW, it "
                  "reduced missed matches by five and kept the false-match count at 18. "
                  "A false match can accept the wrong person. A missed match can block the "
                  "right person. An abstention can trigger a retake or manual review.", ""])
    review = read("paired_review_increment.csv")
    table(lines, ("Dataset", "Gain over IR-101 with FaceNet fallback", "Approximate 95% interval"),
          [(r["dataset"], f"{float(r['improvement_pp']):+.2f} pp",
            f"{float(r['approximate_lo_pp']):+.2f} to {float(r['approximate_hi_pp']):+.2f} pp")
           for r in review])
    lines.extend(["The paired bootstrap resamples identities with shared weights across the two "
                  "policies. Both intervals span zero. The observed gain from EdgeFace review "
                  "therefore remains uncertain on these test pairs.",
                  "", "### Results using permissively licensed model weights", ""])
    permissive_models = {
        "SFace": "SFace",
        "AuraFace": "AuraFace v1",
        "SFace fast path + AuraFace review": "SFace with AuraFace review",
    }
    table(lines, ("Dataset", "Configuration", "Accuracy", "Coverage", "False matches", "Missed matches"),
          [(r["dataset"], permissive_models[r["model"]], percent(r["correct_per_attempt"]),
            percent(r["coverage"]), r["fp"], r["fn"])
           for r in held if r["model"] in permissive_models and r["operating"] == "balanced"
           and r["variant"] in ("frozen", "global_calibration")])
    lines.extend(["SFace is the simpler permissive-weight XQLFW baseline in this workload. "
                  "SFace with AuraFace review reduced XQLFW false matches from six to four and "
                  "increased missed matches from 88 to 109. All three configurations share the same "
                  "detection coverage. Candidates for the next benchmark are MIT-licensed Idiap "
                  "HyperFace IR-50, Apache 2.0 Intel face-reidentification-retail-0095, and "
                  "the public-domain dlib ResNet checkpoint. These are candidate releases and "
                  "have no results in the local tables. "
                  "[Idiap HyperFace checkpoint](https://huggingface.co/Idiap/HyperFace-50k-StyleGAN) · "
                  "[Intel model manifest and license](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/face-reidentification-retail-0095/model.yml) · "
                  "[dlib model release](https://github.com/davisking/dlib-models)",
                  ""])
    prep = read("XQLFW_preprocessing_ablation.csv")
    prep_timing = {r["preprocessing"]: r for r in read("XQLFW_preprocessing_timing.csv")}
    lines.extend(["### XQLFW test of face detection and alignment", "",
                  "SFace was the verifier in all four versions. Each version chose its own cutoff "
                  "on the same 760 calibration pairs, then used the same 874 held-out test pairs. "
                  "The box version keeps YuNet detection and skips landmark alignment. The raw "
                  "center-crop version skips both stages. The retry version keeps the original "
                  "landmark path and retries no-face images at twice the resolution and a YuNet "
                  "confidence threshold of 0.75. Images with multiple detected faces remain unscored.",
                  "", "The existing SFace landmark alignment uses the five points returned by YuNet. "
                  "OpenCV computes a geometric warp to a reference template. Another detector "
                  "that supplies compatible landmarks can be tested with the same alignment "
                  "and encoder. That experiment would isolate detector differences.",
                  "[OpenCV face alignment implementation](https://github.com/opencv/opencv/blob/4.x/modules/objdetect/src/face_recognize.cpp)"])
    table(lines, ("Preprocessing", "Accuracy", "Coverage", "False matches", "Missed matches",
                  "CPU wall p50 ms", "CPU wall p95 ms"),
          [(r["preprocessing"], percent(r["correct_per_attempt"]), percent(r["coverage"]), r["fp"], r["fn"],
            *(f"{float(prep_timing[r['preprocessing']][metric]):.1f}"
              for metric in ("processing_p50_ms", "processing_p95_ms"))) for r in prep])
    by_route = {r["preprocessing"]: r for r in prep}
    aligned = by_route["YuNet with landmark alignment"]
    retry = by_route["Landmark alignment with no-face retry"]
    raw = by_route["Center crop without detection"]
    lines.extend([f"Center cropping scored all {raw['scored']} pairs and produced {raw['fp']} "
                  f"false matches. Landmark alignment produced {aligned['fp']}. The detection "
                  f"retry made {int(retry['scored']) - int(aligned['scored'])} additional "
                  f"decisions and {retry['fp']} total false matches. That supports keeping "
                  "landmark alignment for the current candidate. An Intel OpenVINO detector "
                  "plus its five-point landmark regressor is a permissive replacement candidate "
                  "for a separate detector comparison. "
                  "[Intel detector manifest](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/face-detection-retail-0004/model.yml) · "
                  "[Intel landmark manifest](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/landmarks-regression-retail-0009/model.yml)", ""])
    lines.extend(["The CPU timing sample uses the same 48 held-out pairs for each route, with "
                  "two measured repeats after warm-up. Warm request processing starts with "
                  "in-memory JPEG bytes and ends after scoring or abstaining. An abstention "
                  "skips recognition and can shorten elapsed time. The timed sample yielded "
                  "the same 80 scored requests for baseline alignment and for retry. This timing "
                  "does not isolate latency for the newly recovered pairs.",
                  "", f"[Preprocessing metrics and cutoffs]({LINK}XQLFW_preprocessing_ablation.csv) · "
                  f"[CPU timing samples by route]({LINK}XQLFW_preprocessing_timing.csv)", ""])
    if (OUT / "XQLFW_detector_comparison.csv").is_file():
        lines.extend(["### Intel OpenVINO detector and landmark comparison", "",
                      "Both detector paths used the same SFace encoder and five-point warp. "
                      "Intel's confidence threshold was selected on the calibration split from "
                      "five prespecified values using balanced correctness per attempt. Its "
                      "recognition cutoff used the same calibration rule as YuNet. Each CPU "
                      "timing used the same 48 pairs and two repeats.",
                      "", "[Detector manifest](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/face-detection-retail-0004/model.yml) · "
                      "[Landmark manifest](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/landmarks-regression-retail-0009/model.yml)"])
        table(lines, ("Detector path", "Scored / all pairs", "Accuracy", "False matches",
                      "Missed matches", "CPU p95 ms"),
              [(r["preprocessing"], f"{r['scored']}/{r['pairs']}", percent(r["correct_per_attempt"]),
                r["fp"], r["fn"], f"{float(r['wall_p95_ms']):.1f}")
               for r in read("XQLFW_detector_comparison.csv")])
        lines.extend([f"[Detector comparison and selected cutoffs]({LINK}XQLFW_detector_comparison.csv)", ""])
    lines.extend(["## 6. Runtime, resources and reproducibility", ""])
    cpu = read("cpu_profile.csv")
    table(lines, ("Configuration", "Parameters or initializers", "Weights MiB", "Load ms", "First pair ms",
                  "Warm p50 ms", "Warm p95 ms", "CPU ms/pair", "Host CPU %", "Peak RSS MiB"),
          [(r["model"], f"{int(r['parameters']):,}",
            *(f"{float(r[k]):.2f}" for k in ("checkpoint_mib", "load_ms", "first_pair_ms",
                                            "processing_p50_ms", "processing_p95_ms", "cpu_mean_ms",
                                            "host_capacity_pct", "process_peak_rss_mib"))) for r in cpu])
    table(lines, ("Runtime metric", "How it is measured"),
          [("Parameters", "Sum of PyTorch network parameter elements or floating-point ONNX initializer elements"),
           ("Weight size (MiB)", "Bytes on disk / 1,048,576"),
           ("Model load and first pair (ms)", "Elapsed wall time for loading the encoder weights and, separately, processing the first pair"),
           ("Warm p50 and p95 (ms)", "Median and 95th percentile of wall times across timed pairs"),
           ("CPU ms per pair", "Mean process CPU time spent during one pair"),
           ("Host CPU %", "100 × mean process CPU time / mean wall time / logical cores"),
           ("Peak RSS (MiB)", "Peak resident process bytes reported by Windows / 1,048,576"),
           ("Queue, service and response p95", "95th percentile of arrival to lock, lock to finish, and arrival to finish"),
           ("Burst throughput", "Completed requests / burst elapsed seconds"),
           ("HTTP latency", "Client elapsed time through receipt of the response body")])
    http_results(lines)
    lines.extend(["The timed CPU test uses 24 CALFW pairs per route, four PyTorch or ONNX Runtime "
                  "intra-op threads and two OpenCV threads. JPEG bytes are loaded before timing. "
                  "Warm pair processing includes decoding, face processing and scoring. PyTorch "
                  "counts are network parameters. ONNX counts are floating-point initializer "
                  "elements. Forced review rows measure the two-encoder route itself. The "
                  "separate queue benchmark repeats synchronized bursts. A forced component route "
                  "can differ in encoder order from its scored policy. The actual FastAPI "
                  "upload benchmark produced 248 successful localhost requests across IR-101 "
                  "and the FaceNet fallback. CPU profile measurements use the stated CALFW workload.",
                  "", f"[CPU and memory measurements]({LINK}cpu_profile.csv) · "
                  f"[Queueing under load]({LINK}queue_profile.csv) · "
                  f"[Actual HTTP requests]({LINK}api_http_requests.csv) · "
                  f"[Hardware and runtime versions]({LINK}hardware.json)",
                  "", "Fresh extraction of the original six encoders reproduced all 64,230 prior "
                  "scored comparisons. The audit independently checked 280 fold rows and 92 earlier "
                  "held-out settings. The new fixed-cutoff table was rebuilt from saved pair scores "
                  "and checked against the exported decisions and metric formulas. "
                  "[Detailed audit, code checks and threshold plots](Face%20verification%20benchmark%20audit.md)",
                  "", "## 7. Interpreting the historical milestones", "",
                  "IR-101 with FaceNet fallback achieved 95.23% (5,714 of 6,000 pairs) in the "
                  "original published CALFW fold experiment. That experiment recalibrated "
                  "thresholds for each fold. The main comparison above uses one set of settings "
                  "per dataset and holds out identities. Use the historical score when discussing "
                  "the earlier published-fold benchmark.",
                  "", "The distributed app JSON contains two fixed cutoffs calibrated using the full "
                  "CALFW pair list. The 95.23% historical score came from fold-specific cutoffs. "
                  "The HTTP benchmark checks request handling and timing for both routes. It does "
                  "not constitute a fresh accuracy test of the packaged app.",
                  f"[Offline replay of the shipped cutoffs on saved CALFW and XQLFW scores]({LINK}fixed_app_cutoff_replay.csv)",
                  "", "### Supplemental cross-dataset stress test", "",
                  f"The transfer-only experiment chose settings on CALFW and applied them unchanged "
                  f"to 6,000 XQLFW pairs. Its identity-filtered subset contained {genuine} genuine "
                  f"and {1042-genuine} impostor pairs. This measures cutoff transfer to a different "
                  "benchmark. The main tables above report same-dataset calibration.",
                  "", f"[Cross-dataset results]({LINK}fixed_CALFW_to_XQLFW.csv) · "
                  f"[Cross-dataset coverage plot]({LINK}fixed-transfer-coverage.png)",
                  "", "These are controlled pair-list experiments. A real-world evaluation would "
                  "need an independently collected, representative sample with a fixed release "
                  "configuration and separate measures for face acquisition, liveness, latency "
                  "and user retries. At low false-match targets, report the exact impostor count "
                  "and observed errors. A measured zero can still reflect a small test sample.",
                  "", "## 8. What drove the remaining errors", "",
                  "On XQLFW, the original IR-101 cascade made 84 errors. It missed 48 genuine "
                  "matches and accepted 5 impostors on aligned pairs. On raw fallback pairs, "
                  "it missed 18 genuine matches and accepted 13 impostors. Better detection and "
                  "alignment would reduce reliance on raw crops. Quality-focused encoder training "
                  "would address the larger group of missed genuine matches on aligned pairs. "
                  "These are concrete follow-up experiments. The held-out results above evaluate "
                  "fitted embedding heads with frozen encoders.",
                  ""])
    extension = []
    names = (
        ("score_ensemble.csv", "Original score ensemble"),
        ("score_ensemble_transformer.csv", "Score ensemble with FaceTransformer"),
        ("score_ensemble_permissive.csv", "Permissive-release score ensemble"),
        ("XQLFW_face_transformer.csv", "FaceTransformer"),
        ("XQLFW_face_transformer_center_retry.csv", "FaceTransformer + center retry"),
        ("CALFW_face_transformer.csv", "FaceTransformer"),
        ("CALFW_face_transformer_center_retry.csv", "FaceTransformer + center retry"),
    )
    for filename, caption in names:
        if not (OUT / filename).is_file():
            continue
        results = read(filename)
        shares_cutoff = any(r.get("raw_cutoff_source") == "shared_aligned_cutoff" for r in results)
        for r in results:
            if shares_cutoff and r.get("preprocessing") == "complete":
                continue
            route_labels = {
                "mesh": "FaceMesh only",
                "aligned": "landmark alignment required",
                "complete": "raw fallback with shared cutoff",
                "separate aligned and raw cutoffs": "raw fallback with separate cutoffs",
            }
            route = r.get("preprocessing")
            if r.get("raw_cutoff_source") == "shared_aligned_cutoff":
                detail = "raw fallback using aligned cutoff"
            else:
                detail = route_labels.get(route, route)
            label = f"{caption}, {detail}" if detail else caption
            extension.append((r["dataset"], label, f"{int(r['tp'])+int(r['tn'])}/{r['pairs']}",
                              percent(r["correct_per_attempt"]), percent(r["coverage"]), r["fp"], r["fn"]))
    if extension:
        lines.extend(["### Additional detector and verifier experiments", "",
                      "The Octuplet Loss paper reports 95.12% accuracy on the standard 6,000-pair "
                      "XQLFW protocol with ten-fold cross-validation. We measured its "
                      "released FaceTransformer checkpoint with the local fixed-cutoff protocol. "
                      "FaceMesh provides the first five-point alignment, with YuNet and Intel as "
                      "backup landmark sources. The center retry runs only on images the original "
                      "chain could not align. The complete route also scores raw center crops. "
                      "Separate aligned and raw cutoffs are chosen on calibration pairs for each route. "
                      "If the raw route lacks either class in calibration, use the aligned cutoff. "
                      "Score ensembles use logistic regression on fit identities, then choose a "
                      "single cutoff on calibration identities. The same held-out pairs are reused "
                      "for these exploratory comparisons. The checkpoint release lists MS1M for "
                      "pretraining and fine-tuning. The downloaded ONNX file matched the "
                      "publisher manifest's SHA-256. Training identity overlap remains unverified. "
                      "[Octuplet Loss paper](https://arxiv.org/abs/2207.06726) · "
                      "[MIT-tagged checkpoint and training provenance](https://huggingface.co/Martlgap/FaceTransformerOctupletLoss)"])
        table(lines, ("Dataset", "Configuration", "Correct / all pairs", "Accuracy", "Coverage",
                      "False matches", "Missed matches"), extension)
    if final_check.is_file():
        verified = read(final_check.name)
        result = next(r for r in verified if r["route"] == "total")
        lines.extend(["### Why 68.19%, 90.39% and 95.65% can all be correct", "",
                      "YuNet supplied landmarks for 690 of the 874 XQLFW pairs. SFace "
                      "verified 596 pairs correctly and abstained on 184 attempts. Using the same "
                      "YuNet detections, IR-101 and EdgeFace review got 637 aligned pairs right. "
                      "FaceNet recovered another 153 correct decisions on the raw route. That "
                      "produced 790 correct decisions across the same test set. The newer "
                      "FaceTransformer experiment changes both alignment and the verifier, so "
                      "the overall gain measures the combined change.",
                      "", "The FaceTransformer path tries FaceMesh, YuNet and Intel landmarks. "
                      "A failed alignment triggers a retry on the central 80% of the image enlarged "
                      "2×, with the YuNet confidence cutoff lowered to 0.65. An image still missing "
                      "landmarks uses its center crop. The raw cutoff applies when either image "
                      "used the center crop. The confidence gate and both verification cutoffs "
                      "are fixed for held-out testing."])
        table(lines, ("FaceTransformer route", "Pairs", "Correct", "False matches", "Missed matches"),
              [(r["route"].replace("_", " "), r["pairs"], r["correct"], r["fp"], r["fn"])
               for r in verified])
        raw_result = next(r for r in verified if r["route"] == "raw_fallback")
        raw_impostors = int(raw_result["fp"]) + int(raw_result["tn"])
        lines.extend([f"The raw route accepted {raw_result['fp']} of {raw_impostors} impostor test pairs. "
                      "This route has a small denominator and warrants its own validation. "
                      f"The aligned cutoff used {result['aligned_calibration_pairs']} calibration pairs. "
                      f"The raw cutoff used {result['raw_calibration_pairs']}, of which {result['raw_calibration_impostors']} were "
                      "impostor pairs. The observed full-coverage accuracy clears the study target, "
                      "with limited evidence for the raw cutoff on novel impostors.",
                      "", f"The paired accuracy gain against the original three-stage cascade was "
                      f"{float(result['gain_pp']):+.2f} percentage points. The approximate paired "
                      f"identity-bootstrap interval was {float(result['approximate_lo_pp']):+.2f} to "
                      f"{float(result['approximate_hi_pp']):+.2f} points. These estimates reflect "
                      "the same previously examined XQLFW test cohort.",
                      "", f"![FaceTransformer scores and frozen cutoffs]({LINK}XQLFW_face_transformer_scores.png)",
                      "", f"[Independent FaceTransformer replay]({LINK}XQLFW_face_transformer_verified.csv)"])
    if final_check.is_file():
        lines.extend(["", "### Why the cutoff moved from 0.227 to 0.779", "",
                      "The packaged app cutoff of 0.227 applies to AdaFace IR-101 and was calibrated "
                      "using the CALFW pair list. FaceTransformer uses a different embedding and "
                      "preprocessing chain. On the same 690 XQLFW test pairs that both aligned "
                      "pipelines scored, the median impostor score was −0.004 for IR-101 and 0.719 "
                      "for FaceTransformer. The corresponding genuine medians were 0.393 and 0.869. "
                      "The score ranges shifted upward for both classes. The same numeric cutoff "
                      "therefore gives very different decisions.",
                      "", "For illustration, applying the app's 0.227 cutoff to FaceTransformer "
                      "would accept all 173 impostor pairs on its aligned XQLFW route. The "
                      "calibrated 0.779 cutoff accepted four. The raw route uses its own 0.698 cutoff. "
                      "Cosine similarity is a comparison between vectors on a −1 to 1 scale. "
                      "It carries no direct probability interpretation."])
    if (OUT / "XQLFW_face_transformer_timing.csv").is_file():
        timer = read("XQLFW_face_transformer_timing.csv")[0]
        lines.extend(["", "### FaceTransformer CPU timing", "",
                      f"Median wall time was {float(timer['wall_p50_ms']):.1f} ms and p95 was "
                      f"{float(timer['wall_p95_ms']):.1f} ms on {timer['requests']} sequential "
                      "requests. The harness used 48 held-out XQLFW pairs, two repeats and four "
                      "warm-up requests. Timing includes JPEG decoding, detection and retry when "
                      "needed, embeddings and scoring. JPEG bytes were already in memory. "
                      f"The requests reproduced cached routes and decisions with a maximum "
                      f"cosine change of {float(timer['max_score_delta']):.6f}. An independent "
                      "live rerun matched the same cached outputs and measured 176.1 ms median and "
                      "219.0 ms p95. "
                      "The measured FaceTransformer path is a local research runner. The HTTP "
                      "concurrency table applies to the packaged IR-101 and FaceNet API.",
                      "", f"[FaceTransformer timing and replay]({LINK}XQLFW_face_transformer_timing.csv)"])
    lines.extend(["", "## 9. Independent code and results review", "",
                  "A separate reviewer started with the workspace files and replayed confusion "
                  "counts, inspected preprocessing and exercised the CPU scoring routes. The "
                  "review found that the command-line wrapper rejected the packaged calibration "
                  "JSON and that one cascade statistic combined EdgeFace review with raw FaceNet "
                  "fallback. The command now accepts and validates the packaged JSON. The tables "
                  "count the two routes independently.",
                  "", "The package documentation labels the historical fold result and the shipped "
                  "fixed cutoffs explicitly. The benchmark exports record calibration scores and "
                  "decisions for each configuration with a continuous score, so a second "
                  "implementation can recover the selected cutoff and verify the resulting metrics. "
                  "Archive verification checks CRC and confirms that the Windows app ZIP contains "
                  "the updated source.",
                  "", "### What reproduces and what still limits the conclusions", ""])
    table(lines, ("Review question", "Finding and consequence"),
          [("Do the reported decisions add up?",
            "Two reviewers replayed cutoffs, labels, routes and confusion counts from pair-level files. "
            "The headline results reproduced. The checks establish numerical reproducibility of these runs."),
           ("Why did the test size shrink?",
            "One identity hash assigns roughly 55% of people to fitting, 20% to calibration, and "
            "25% to testing. Both endpoints must be in the same split. CALFW retained 742 genuine "
            "and 172 impostor test pairs. XQLFW retained 695 and 179. The genuine-heavy mix makes "
            "raw accuracy more sensitive to missed matches. Inspect FMR and FNMR alongside it."),
           ("Did test labels set the cutoffs?",
            "The replay recovered the cutoffs from calibration pairs with disjoint local identities. "
            "Earlier experiments used these test cohorts, so the comparisons remain exploratory. "
            "Checkpoint training-identity overlap remains unresolved."),
           ("Can we attribute the gain to one model?",
            "The final FaceTransformer pipeline changed the verifier, detector chain, retry and raw "
            "route. The preprocessing and Intel/SFace tests isolate narrower differences. "
            "The aggregate FaceTransformer gain measures the combined pipeline change."),
           ("Can we rely on fallback FMR?",
            "XQLFW raw calibration included two impostor pairs. The XQLFW raw route accepted two "
            "of six test impostors. CALFW had zero raw calibration pairs and reused its aligned "
            "cutoff. Each condition needs a larger independent raw-route sample."),
           ("Does the benchmark describe deployed accuracy and speed?",
            "Historical CALFW pair folds recalibrated thresholds across folds. The shipped API uses "
            "fixed IR-101 and FaceNet cutoffs, and localhost bursts used one fixture per route. "
            "FaceTransformer timing covers warm sequential requests. Representative release "
            "accuracy, user retries, mixed load and liveness require separate measurements."),
           ("Which checkpoints can be distributed?",
            "Model source, checkpoint license and training-data provenance are separate. The "
            "tested commercial-use constraints are recorded per checkpoint. The FaceTransformer "
            "download matched its publisher hash. The report records the release's MIT tag and "
            "its MS1M provenance.")])
    lines.extend(["## Results and review evidence", ""])
    table(lines, ("Evidence", "Contents"),
          [(f"[Verification metrics]({LINK}metrics.csv)", "All models and both operating points"),
           (f"[Published fold rows]({LINK}fold_metrics.csv)", "Per-fold cutoffs and decisions summarized as metrics"),
           (f"[Dataset splits]({LINK}partitions.csv)", "Genuine and impostor counts for every partition"),
           (f"[Preprocessing comparison]({LINK}XQLFW_preprocessing_ablation.csv)", "YuNet alignment, box crop, raw crop and retry"),
           (f"[Detector comparison]({LINK}XQLFW_detector_comparison.csv)", "YuNet and Intel using SFace"),
           (f"[Original score ensemble]({LINK}score_ensemble.csv)", "Both datasets with fixed calibration"),
           (f"[CALFW FaceTransformer]({LINK}CALFW_face_transformer_center_retry.csv)", "Route metrics and cutoffs"),
           (f"[XQLFW FaceTransformer]({LINK}XQLFW_face_transformer_center_retry.csv)", "Route metrics and cutoffs"),
           (f"[Independent CALFW replay]({LINK}CALFW_face_transformer_verified.csv)", "Pair counts and route confusion counts"),
           (f"[Independent XQLFW replay]({LINK}XQLFW_face_transformer_verified.csv)", "Pair counts and route confusion counts"),
           (f"[Integrity checks]({LINK}integrity_audit.json)", "Dataset verification and source/evidence hashes"),
           (f"[Checkpoint manifest]({LINK}model_manifest.csv)", "Weights, file sizes and SHA-256 values")])
    lines.extend(["## Run the benchmark", "",
                  "Open PowerShell in the project root and run the following command. "
                  "The default verifies the prepared workspace and regenerates this report. "
                  "It checks checkpoint hashes and recomputes aggregate results from saved evidence.",
                  "", "```powershell", r"& '.\Run Benchmark.cmd'", "```", "",
                  "The runner also accepts scores, face-transformer and latency. See the root "
                  "README for prerequisites, what each mode rebuilds and where outputs are written.",
                  "", "[Benchmark setup and commands](../README.md)", ""])
    (ROOT / "reports/Face verification project and benchmark.md").write_text(chr(10).join(lines), encoding="utf-8")
    print(f"Verified {len(rows)} fixed-cutoff result rows from pair-level evidence.")


if __name__ == "__main__":
    main()
