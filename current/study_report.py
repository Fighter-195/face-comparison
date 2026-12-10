"""Generate the mentor report from completed study outputs."""

import csv
import json
import math
import os
from pathlib import Path

from study_embeddings import OUT, ROOT, STUDY_MODELS




def read(name):
    with (OUT / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def pct(value):
    number = float(value)
    return f"{100 * number:.2f}%" if math.isfinite(number) else "n/a"


def table(lines, headers, rows):
    lines.extend(["", "| " + " | ".join(headers) + " |",
                  "| " + " | ".join("---" for _ in headers) + " |"])
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def main():
    metrics = read("metrics.csv")
    profiles = read("cpu_profile.csv")
    hardware = json.loads((OUT / "hardware.json").read_text())
    queue = read("queue_profile.csv")
    audit = read("dataset_audit.csv")
    partitions = read("partitions.csv")
    artifact_path = Path(os.path.relpath(OUT, ROOT / "reports")).as_posix()
    lines = ["# Face verification benchmark",
             "",
             "The study measures one-to-one verification of labeled image pairs. CALFW stresses "
             "age differences and XQLFW stresses quality differences. Both protocols contain 3,000 "
             "genuine and 3,000 impostor comparisons. "
             "[CALFW paper](https://arxiv.org/abs/1708.08197) · "
             "[XQLFW paper](https://arxiv.org/abs/2108.10290)",
             "",
             "## Results against the 95% target"]
    for dataset in ("CALFW", "XQLFW"):
        held = [r for r in metrics if r["dataset"] == dataset and r["protocol"] == "identity_disjoint"
                and r["operating"] == "balanced"]
        best = max(held, key=lambda r: float(r["correct_per_attempt"]))
        attainment = "met" if float(best["correct_per_attempt"]) >= .95 else "missed"
        lines.extend(["", f"**{dataset}.** {best['model']} ({best['variant'].replace('_', ' ')}) led "
                      f"with {pct(best['correct_per_attempt'])} correct per attempt, "
                      f"{pct(best['accuracy'])} on scored pairs and {pct(best['coverage'])} coverage. "
                      f"It {attainment} the 95% per-attempt target across {best['pairs']} test pairs. "
                      f"FMR was {pct(best['fmr'])} and FNMR was {pct(best['fnmr'])}. "
                      "This is a retrospective comparison of the evaluated configurations."])
    arc_metrics = [r for r in metrics if (r["model"], r["variant"], r["protocol"]) ==
                   ("ArcFace", "frozen", "identity_disjoint") and r["operating"] == "balanced"]
    if arc_metrics:
        table(lines, ("Dataset", "ArcFace accuracy on scored pairs", "Coverage", "Correct per attempt", "FMR"),
              [(r["dataset"], *(pct(r[k]) for k in ("accuracy", "coverage", "correct_per_attempt", "fmr")))
               for r in arc_metrics])
        selected = {r["model"]: r for r in metrics if r["dataset"] == "XQLFW"
                    and r["operating"] == "balanced" and r["variant"] == "global_calibration"}
        review = selected["EdgeFace fast path + ArcFace review"]
        fallback = selected["EdgeFace + IR-101 review + raw fallback"]
        lines.extend([f"On XQLFW, EdgeFace-to-ArcFace review scored {pct(review['accuracy'])} "
                      f"of the scored pairs correctly, with {pct(review['coverage'])} coverage. "
                      f"ArcFace ran on {review['secondary_routed']} test pairs. The EdgeFace-to-IR-101 "
                      f"review with raw fallback reached {pct(fallback['correct_per_attempt'])} correct "
                      f"per attempt at {pct(fallback['fmr'])} FMR and {pct(fallback['coverage'])} coverage."])
    edge_policy = "AdaFaceIR101 + EdgeFace review + FaceNet fallback"
    xqlfw_edge = {r["operating"]: r for r in metrics
                  if r["dataset"] == "XQLFW" and r["model"] == edge_policy}
    balanced = xqlfw_edge["balanced"]
    strict = xqlfw_edge["fmr_1pct"]
    fastest = min((r for r in profiles if r["model"] != "YuNet" and " with " not in r["model"]),
                  key=lambda r: float(r["processing_p95_ms"]))
    lines.extend(["", f"On XQLFW, the stricter cutoff for the three-stage cascade changed FMR "
                  f"from {pct(balanced['fmr'])} to {pct(strict['fmr'])} and FNMR from "
                  f"{pct(balanced['fnmr'])} to {pct(strict['fnmr'])}. "
                  f"{fastest['model']} had the lowest warm CPU p95 among the standalone encoders "
                  f"at {float(fastest['processing_p95_ms']):.1f} ms.", "", "## Method",
                  "", "YuNet detects faces at confidence 0.85. Exactly one detection per image is "
                  "required for the single-encoder path. SFace landmarks align each face, and each "
                  "encoder uses its own input normalization. Unit-normalized embeddings are compared "
                  "by cosine similarity. The fallback scores square center crops of both originals "
                  "with FaceNet. The EdgeFace review uses a fixed ±0.02 band and AuraFace uses "
                  "SFace review within ±0.03.",
                  "", "Published-fold results fit cutoffs on nine pair folds and apply them to the "
                  "remaining fold. These pair folds can share identities. The original pretraining "
                  "datasets were not audited for overlap with test identities. For the identity-disjoint "
                  "study a deterministic identity hash partitions each dataset into approximately "
                  "55% fit, 20% calibration and 25% test by identity. Pairs crossing partitions "
                  "are excluded. The frozen and fitted versions use identical test pairs. Each "
                  "fitted head learns one scale per embedding dimension with regularized "
                  "binary cross-entropy and 60 Adam steps. Encoder weights remain frozen.",
                  "", "The balanced cutoff maximizes calibration recall minus FMR. The stricter "
                  "cutoff maximizes recall subject to at most 1% empirical calibration FMR for the "
                  "relevant stage in legacy cascades. New globally calibrated policies normalize each "
                  "model on fit impostors, either review near a fit-only gate or fuse scores, "
                  "and choose a single cutoff for the routed score distribution on calibration pairs. "
                  "The current benchmark test identities have been evaluated before, so new "
                  "policies are exploratory and need an independent confirmatory benchmark. "
                  "Observed test FMR is reported and can exceed 1%, especially "
                  "for cascades and small routed subsets. Identity partitioning removes cross-partition "
                  "impostor pairs, so the test sets are approximately 80% genuine. An always-match "
                  "baseline thus scores around 80% accuracy while accepting every impostor. Read correct "
                  "per attempt together with class-specific error rates and balanced accuracy. "
                  "One error changes the measured rate by "
                  "100 divided by the number of scored trials in that class, in percentage points. "
                  "Pairs can repeat identities, so pair counts overstate the number of independent "
                  "observations. Raw transfer measures score-threshold "
                  "portability between overlapping datasets.",
                  "", "### Protocol audit"])
    table(lines, ("Dataset", "Images", "Identities", "Shared identities", "Pairs free of shared identities"),
          [(r["dataset"], r["images"], r["identities"], r["shared_identities"],
            r["pairs_without_shared_identity"]) for r in audit])
    table(lines, ("Dataset", "Split", "Genuine", "Impostor"),
          [(r["dataset"], r["split"], r["same"], r["different"]) for r in partitions])
    for dataset in ("CALFW", "XQLFW"):
        lines.extend([f"## {dataset}", ""])
        path = ROOT / "runs" / f"{dataset}-fresh" / "detections.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            detections = [row["status"] for row in csv.DictReader(stream)]
        lines.extend([f"YuNet found one face in {detections.count('ok'):,} of {len(detections):,} "
                      f"referenced images. It found zero in {detections.count('no_face'):,} and "
                      f"multiple faces in {detections.count('multiple_faces'):,}. "
                      f"Unreadable images totaled {detections.count('unreadable'):,}.",
                      "", "### Published pair folds, balanced cutoff"])
        select = [r for r in metrics if r["dataset"] == dataset]
        for protocol, operating, header in (
            ("published_pair_folds", "balanced", None),
            ("identity_disjoint", "balanced", "Identity-disjoint test, balanced cutoff"),
            ("identity_disjoint", "fmr_1pct", "Identity-disjoint test, 1% calibration FMR target"),
        ):
            if header:
                lines.extend([f"### {header}"])
            table(lines, ("Model", "Variant", "Scored", "Accuracy", "Correct/attempt", "Precision",
                          "Recall", "F1", "FMR", "FNMR", "TP/TN/FP/FN"),
                  [(r["model"], r["variant"].replace("_", " "), f"{r['scored']}/{r['pairs']}",
                    *(pct(r[key]) for key in ("accuracy", "correct_per_attempt", "precision", "recall",
                                             "f1", "fmr", "fnmr")),
                    "/".join(r[key] for key in ("tp", "tn", "fp", "fn")))
                   for r in select if (r["protocol"], r["operating"]) == (protocol, operating)])
        lines.extend([f"![{dataset} cosine scores]({artifact_path}/{dataset}-similarities.png)",
                      "", f"![{dataset} threshold sweep]({artifact_path}/{dataset}-threshold-sweep.png)",
                      "", f"![{dataset} operating curves]({artifact_path}/{dataset}-operating-curves.png)", ""])
    lines.extend(["## Cascade routing", ""])
    table(lines, ("Dataset", "Policy", "Operating point", "Test pairs", "Secondary routes", "Raw fallbacks"),
          [(r["dataset"], r["model"], r["operating"], r["pairs"], r["secondary_routed"],
            r["raw_fallback_count"]) for r in metrics if r["variant"] in ("cascade", "global_calibration")])
    lines.extend(["The secondary-route count records completed secondary scoring routes. "
                  "Completed raw fallback attempts have their own count.", ""])
    lines.extend(["## Effect of training the embedding head", "",
                  "Changes below are measured in percentage points on the same held-out pairs. "
                  "A positive FMR change means more impostors were accepted."])
    tuned_rows = []
    held_balanced = [r for r in metrics if r["protocol"] == "identity_disjoint" and r["operating"] == "balanced"]
    frozen = {(r["dataset"], r["model"]): r for r in held_balanced if r["variant"] == "frozen"}
    for r in held_balanced:
        if r["variant"] != "trained_embedding_head":
            continue
        baseline = frozen[r["dataset"], r["model"]]
        tuned_rows.append((r["dataset"], r["model"], r["head_parameters"],
                           *(f"{100*(float(r[k])-float(baseline[k])):+.2f}" for k in
                             ("correct_per_attempt", "fmr", "fnmr"))))
    table(lines, ("Dataset", "Model", "Learned scales", "Correct/attempt pp", "FMR pp", "FNMR pp"), tuned_rows)
    lines.extend(["## Cross-dataset cutoff transfer", "",
                  "Each cutoff is calibrated using scored pairs from the source benchmark. The target "
                  "rows labeled as independent omit every target pair containing a source identity. "
                  "This controls overlap in the benchmark pair lists. Encoder training provenance "
                  "remains a separate question."])
    table(lines, ("Calibration", "Target", "Subset", "Model", "Correct/attempt", "FMR", "FNMR"),
          [(r["calibration_dataset"], r["test_dataset"], r["subset"].replace("_", " "), r["model"],
            *(pct(r[k]) for k in ("correct_per_attempt", "fmr", "fnmr")))
           for r in read("cross_dataset.csv") if r["operating"] == "balanced"])
    lines.extend(["## Runtime and footprint", "",
                  f"CPU environment was {hardware['processor']}, with {hardware['physical_cores']} "
                  f"physical cores, {hardware['logical_cpus']} logical CPUs and "
                  f"{hardware['ram_mib']/1024:.1f} GiB RAM. Runtime versions were Python "
                  f"{hardware['python']}, PyTorch {hardware['torch']}, and OpenCV {hardware['opencv']}. "
                  "PyTorch and ONNX Runtime used four intra-op threads. OpenCV used two threads.", "",
                  "Fresh CPU processes each run the same 24 eligible CALFW pairs. Model load measures "
                  "checkpoint initialization after imports and after shared detector and aligner initialization. "
                  "Recognizer counts and checkpoint sizes cover the encoding models listed in that row. "
                  "Process RSS includes the shared components. First pair includes the initial forward pass. "
                  "Warm processing includes JPEG decoding, face detection and alignment when applicable, "
                  "two embeddings and scoring. JPEGs are read into memory ahead of the timed workload to remove cross-model disk-cache bias. "
                  "Use the encoder-stage columns in cpu_profile.csv to compare model compute. "
                  "CPU milliseconds sum compute time across threads. "
                  "Effective cores divide process CPU time by wall time. Host CPU percent divides "
                  "effective cores by all logical CPUs. RSS is process working set "
                   "and includes runtime allocations. MiB uses 1,048,576 bytes. The FaceNet fallback row uses 24 detection-rejected pairs. The review rows force the secondary model on all 24 eligible pairs to measure the two-encoder route. Each route row loads both encoders. ONNX counts describe "
                  "floating-point initializer elements and PyTorch counts describe network parameters. "
                  "Hardware and stage-level breakdowns are in the run directory."])
    table(lines, ("Model", "Parameters / initializers", "Weight MiB", "Load ms", "First pair ms",
                  "p50 ms", "p95 ms", "CPU ms", "Cores", "Host CPU %", "Warm RSS MiB", "Peak RSS MiB"),
          [(r["model"], f"{int(r['parameters']):,}",
            *(f"{float(r[k]):.2f}" for k in ("checkpoint_mib", "load_ms", "first_pair_ms",
                                            "processing_p50_ms", "processing_p95_ms", "cpu_mean_ms",
                                            "effective_cpu_cores", "host_capacity_pct", "after_warmup_rss_mib",
                                            "process_peak_rss_mib"))) for r in profiles])
    lines.extend([f"![CPU comparison]({artifact_path}/cpu-comparison.png)",
                  "", f"![Held-out accuracy versus warm CPU latency]({artifact_path}/accuracy-latency.png)",
                  "", "A synchronized in-process burst test measures wait for a single service lock, "
                  "processing under that lock and response time from arrival. It excludes HTTP upload "
                  "and transport. Each burst width uses four repeats. Process CPU time per request "
                  "under load is recorded in the queue CSV."])
    table(lines, ("Model", "Concurrent", "p95 queue ms", "p95 service ms", "p95 response ms", "Median req/s"),
          [(r["model"], r["burst"], *(f"{float(r[k]):.2f}" for k in
             ("queue_p95_ms", "service_p95_ms", "response_p95_ms", "median_requests_per_second")))
           for r in queue])
    if (OUT / "integrity_audit.json").is_file():
        audit_details = json.loads((OUT / "integrity_audit.json").read_text())
        lines.extend(["## Independent verification", "",
                      "The seven encoders produced new embeddings and all metric tables were recalculated. "
                      "The common scoring inputs use the archived crops so score replication can isolate "
                      "model and metric differences from upstream pixel changes. The detector and aligner "
                      "also ran independently from raw images, and the audit compared every resulting crop. "
                      "The held-out files preserve pair identifiers, scores where available, and decisions. "
                      "An independent confusion-matrix calculation reconstructs reported fold and held-out "
                      "metrics. A brute-force threshold check covers tied scores, the reject-all endpoint "
                      "and calibration FMR limits."])
        table(lines, ("Dataset", "Verified crops", "Crops with changed pixels", "Max channel delta",
                      "Largest mean per-crop channel delta", "Raw duplicate groups across splits"),
              [(r["dataset"], r["verified_crops"], r["crop_pixel_differences"], r["max_channel_delta"],
                f"{r['max_image_mean_channel_delta']:.4f}", r["cross_split_duplicate_groups"])
               for r in audit_details["datasets"]])
        replication = read("reproduction_deltas.csv")
        table(lines, ("Dataset", "Original model", "Scored pairs", "Max cosine delta", "Deltas > 0.0001"),
              [(r["dataset"], r["model"], r["scored"], f"{float(r['max_absolute_score_delta']):.8f}",
                r["outside_1e4_tolerance"]) for r in replication])
        lines.extend(["### Paired estimates", "",
                      "The same held-out pairs are used for all model comparisons. Approximate 95% intervals "
                      "resample identities with the same weights across models. A genuine pair receives "
                      "its identity weight once. An impostor pair receives the product of its two weights. "
                      "The 2,000 replicates reflect test-sample variation conditional on the fitted settings. "
                      "Intervals are exploratory and unadjusted for multiple comparisons. "
                      "[NIST ROC uncertainty](https://www.nist.gov/publications/validation-nonparametric-two-sample-bootstrap-roc-analysis-large-datasets) "
                      "· [Owen, pigeonhole bootstrap](https://projecteuclid.org/journals/annals-of-applied-statistics/volume-1/issue-2/The-pigeonhole-bootstrap/10.1214/07-AOAS122.full)"])
        table(lines, ("Dataset", "Policy", "Change against frozen IR-101, pp", "Approximate 95% interval, pp"),
              [(r["dataset"], r["model"], f"{float(r['delta_pp']):+.2f}",
                f"{float(r['approximate_lo_pp']):+.2f} to {float(r['approximate_hi_pp']):+.2f}")
               for r in read("paired_identity_bootstrap.csv")
               if r["operating"] == "balanced" and
               (r["variant"] in ("global_calibration", "cascade")
                or (r["model"] == "ArcFace" and r["variant"] == "frozen"))])
        if (OUT / "crop_sensitivity.csv").is_file():
            r = read("crop_sensitivity.csv")[0]
            lines.extend([f"In a CALFW sensitivity rerun, IR-101 rescored all pairs on the freshly rebuilt "
                          f"crops. The largest cosine change was {float(r['max_cosine_change']):.6f}. "
                          f"At the fixed original cutoff, {r['changed_test_decisions']} of "
                          f"{r['test_scored_pairs']} scored held-out decisions changed.", ""])

    if (OUT / "api_http_requests.csv").is_file():
        from statistics import median
        from benchmark_local_api import percentile95

        raw_http = read("api_http_requests.csv")
        burst_summary = read("api_http_bursts.csv")
        lines.extend(["## Localhost HTTP upload benchmark", "",
                      "The actual FastAPI app ran in its own process with one server worker. A warmed "
                      "multipart image pair was sent for each of the two production scoring routes. "
                      "Four bursts were measured at each concurrency. Client latency covers connection, "
                      "upload, queueing, work and the response body. The server processing timer starts "
                      "after its shared model lock is acquired and includes image decoding."])
        http_rows = []
        for endpoint in ("AdaFaceIR101", "FaceNet"):
            for width in ("1", "2", "4", "8", "16"):
                requests = [r for r in raw_http if r["configuration"] == endpoint and r["burst_requests"] == width]
                summary = [r for r in burst_summary if r["configuration"] == endpoint
                           and r["burst_requests"] == width]
                http_rows.append((endpoint, width, len(requests),
                                  f"{percentile95([float(r['client_ms']) for r in requests]):.1f}",
                                  f"{median(float(r['processing_ms']) for r in requests):.1f}",
                                  f"{median(float(r['throughput_per_second']) for r in summary):.2f}"))
        table(lines, ("Scoring route", "Concurrent", "Requests", "Client p95 ms",
                      "Server processing p50 ms", "Median req/s"), http_rows)

    lines.extend(["## Earlier project results", "",
                  "The earlier CALFW run reported 5,714/6,000 (95.23%) for IR-101 plus FaceNet, "
                  "with 37 false matches and 249 missed matches. EdgeFace review at ±0.02 gave "
                  "5,711 correct, 28 false matches and 261 misses. At ±0.04 it gave 5,709 correct, "
                  "20 false matches and 271 misses. Those settings were originally calibrated on "
                  "CALFW. The archived 95.23% figure used pair-fold calibration with possible identity "
                  "overlap. Replaying the frozen score files recreated all five saved review-width tables. "
                  "The earlier localhost test used one warmed pair and two bursts per "
                  "setting. Four workers × four threads completed a burst of four in 0.520 s "
                  "(7.69 comparisons/s), versus 1.313 s with one worker.",
                  "", "## Checkpoints and interpretation", "",
                  "- **AdaFace IR-18 and IR-101** use the WebFace4M checkpoints. AdaFace uses a "
                  "quality-adaptive training margin. The published model is available for "
                  "noncommercial research. [AdaFace repository](https://github.com/mk-minchul/AdaFace)",
                  "- **AuraFace v1** is the permissive higher-capacity candidate tested here. Its "
                  "publisher labels the weights Apache 2.0. "
                  "[AuraFace model card](https://huggingface.co/fal/AuraFace-v1)",
                  "- **SFace** supplies a light OpenCV encoder and the common aligner. Its model "
                  "directory lists Apache 2.0. "
                  "[OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)",
                  "- **EdgeFace XS gamma 0.6** is a compact hybrid architecture. **FaceNet "
                  "InceptionResnetV1** uses the VGGFace2 checkpoint. The local EdgeFace checkpoint "
                  "matches the SHA-256 of Idiap's CC BY-NC-SA 4.0 release. FaceNet's MIT code terms "
                  "do not establish the exact checkpoint's redistribution grant. "
                  "[Idiap EdgeFace checkpoint and hash](https://huggingface.co/Idiap/EdgeFace-XS-GAMMA/blob/main/edgeface_xs_gamma_06.pt) · "
                  "[FaceNet implementation](https://github.com/timesler/facenet-pytorch)",
                  "- **ArcFace R50** uses InsightFace buffalo_l w600k_r50. InsightFace publishes MIT code "
                  "and limits its public pretrained packages to noncommercial research by default. "
                  "AuraFace uses an ArcFace-style loss with separately released weights. "
                  "[ArcFace paper](https://arxiv.org/abs/1801.07698) · "
                  "[InsightFace weights and terms](https://github.com/deepinsight/insightface)",
                  "- **Additional research candidates.** GhostFaceNets and CVLFace publish code "
                  "and checkpoints. GhostFaceNets targets compact encoders. CVLFace publishes "
                  "larger architectures and benchmark results. Neither was measured locally, and "
                  "each checkpoint requires its own terms review. GhostFaceNets is the compact "
                  "comparison for EdgeFace. A published CVLFace R100 or transformer is a capacity "
                  "comparison for IR-101. Idiap HyperFace 50k StyleGAN publishes "
                  "an MIT-tagged synthetic-data IR-50 checkpoint. "
                  "[HyperFace checkpoint](https://huggingface.co/Idiap/HyperFace-50k-StyleGAN) · "
                  "[GhostFaceNets](https://github.com/HamadYA/GhostFaceNets) · "
                  "[CVLFace](https://github.com/mk-minchul/CVLface)",
                  "", "Accuracy, precision, recall, F1, FMR and FNMR use scored pairs. Precision "
                  "is the genuine share of accepted pairs, recall the accepted share of genuine "
                  "pairs, and F1 their harmonic mean. FMR is accepted impostors divided by scored "
                  "impostors. FNMR is rejected genuine pairs divided by scored genuine pairs. "
                  "The audit CSV also gives false matches per impostor attempt and genuine rejection "
                  "or abstention per genuine attempt. These expose errors that conditional rates omit. "
                  "EER linearly interpolates the crossing of FMR and FNMR on the scored pairs. "
                  "Correct per attempt counts abstentions in its denominator. The machine-readable "
                  "metrics also contain specificity, balanced accuracy, area under the ROC curve, "
                  "average precision and interpolated EER for continuous scores. Precision depends "
                  "on the benchmark's class mix. These public benchmarks do not establish results "
                  "on student photos or verify liveness. A center crop can contain multiple faces or no "
                  "face, so higher fallback coverage alone does not validate that policy for identity decisions. "
                  "[NIST 1:1 face verification evaluation](https://pages.nist.gov/frvt/html/frvt11.html)",
                  "", "## Reproduce", "",
                  "From the project root, use the CUDA Python environment to run "
                  "`current/study_prepare_xqlfw.py`, then `current/prepare_faces.py --dataset "
                  "datasets/XQLFW --out runs/XQLFW-fresh`, `current/study_embeddings.py`, "
                  "`current/study_evaluate.py`, `current/study_profile.py`, "
                  "`current/study_plots.py` and `current/study_report.py`, in order.",
                  "", "Run artifacts include the pair-fold and held-out metric CSVs, saved diagonal "
                  "heads, threshold transfer, coverage counts, stage timing, burst latency, checkpoint hashes and plots."])
    if OUT.name == "verification-audit":
        lines.extend(["", "### Audit rerun commands", "",
                      "The official ArcFace R50 ONNX is the w600k_r50.onnx member of buffalo_l.zip. "
                      "Extract only that recognition checkpoint as models/comparison/ArcFace-R50-buffalo_l.onnx. "
                      "Use the existing CALFW and XQLFW reference crop folders for the embedding replay "
                      "and rebuild both detector manifests independently for the integrity check.",
                      "", "```powershell",
                      "$env:FACE_STUDY_OUT = 'runs/verification-audit'",
                      "$python = '.venv-cuda/Scripts/python.exe'",
                      "New-Item -ItemType Directory -Force $env:FACE_STUDY_OUT | Out-Null",
                      "& $python current/prepare_faces.py --dataset datasets/CALFW --out (Join-Path $env:FACE_STUDY_OUT prepare-CALFW)",
                      "& $python current/prepare_faces.py --dataset datasets/XQLFW --out (Join-Path $env:FACE_STUDY_OUT prepare-XQLFW)",
                      "& $python current/study_embeddings.py",
                      "& $python current/study_evaluate.py",
                      "& $python current/study_integrity.py",
                      "& $python current/study_profile.py",
                      "& $python current/study_api_audit.py",
                      "& $python current/study_plots.py",
                      "& $python current/study_report.py",
                      "```", "",
                      "The embedding script resumes by skipping caches already present in its output directory. "
                      "For a fresh replay, point FACE_STUDY_OUT to an empty audit directory before running. "
                      "The integrity check compares against the archived prior study and records source and "
                      "output hashes. The CALFW mirror and the crop-sensitivity cache are optional audit inputs.",
                      "", "### Candidate combinations for a fresh benchmark", "",
                      "- **Research accuracy:** ArcFace R50 and IR-101 score fusion has a measured "
                      "two-encoder compute cost. Use ID-disjoint calibration before comparing it with "
                      "the cheaper EdgeFace-to-ArcFace review gate.",
                      "- **Permissive-weight baseline:** the measured SFace-to-AuraFace gate can be "
                      "compared with SFace-to-HyperFace after integrating Idiap's checkpoint. These gates "
                      "save compute only when the primary path handles a substantial fraction of requests.",
                      "- **Detection recovery:** compare a second landmark detector against manual "
                      "review or a retake when YuNet abstains. Keep multi-face cases separate from "
                      "no-face cases. Measure recovered genuine decisions and added false matches by route. "
                      "The current raw FaceNet fallback remains a research comparator."])
    report_name = "Face verification benchmark audit.md" if OUT.name == "verification-audit" else "Face verification benchmark.md"
    (ROOT / "reports" / report_name).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
