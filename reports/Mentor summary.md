# Face verification project and benchmark

## Results at a glance

The service compares two photos of a claimed identity. CALFW tests differences in age. XQLFW tests differences in image quality. The benchmark measures correct decisions, error types, and how long the CPU takes to process each pair.

| Dataset | Best observed pipeline | Accuracy | False matches | Missed matches |
| --- | --- | --- | --- | --- |
| CALFW | AdaFace IR-101 + EdgeFace review + FaceNet fallback | 856/914 (93.65%) | 5 | 53 |
| XQLFW | FaceTransformer + landmark retry + center-crop fallback | 836/874 (95.65%) | 6 | 32 |

The older **95.23%** was 5,714/6,000 on CALFW's ten published folds, with a cutoff calibrated on the other nine folds each time. The figures above use fixed cutoffs and hold out identities. The XQLFW cohort was reused during development, so its 95.65% is exploratory.

## How the test and cutoffs were set

| Dataset | Fit pairs | Calibration pairs | Test pairs | Cross-group pairs |
| --- | --- | --- | --- | --- |
| CALFW | 2,599 | 724 | 914 (742 genuine, 172 impostor) | 1,763 |
| XQLFW | 2,605 | 760 | 874 (695 genuine, 179 impostor) | 1,761 |

Each original protocol has 6,000 pairs. We assigned each identity to a group by hashing its name with the fixed seed string `study-2026:`. Buckets 0–54 go to fit, 55–74 to calibration and 75–99 to test. Both identities in a pair must belong to the same group. More impostor pairs cross groups because an impostor pair has two different identities.

Fit pairs trained optional small heads while the encoders stayed frozen. Calibration pairs selected the cutoff that maximized genuine recall minus false-match rate. Ties went to the higher cutoff. After calibration, a score at or above the route's cutoff meant match. Test labels were used to count decisions. Potential overlap with pretraining remains unknown.

### Metric definitions

Accuracy = (TP + TN) / all pairs. Coverage = scored / all pairs. A pair without a decision stays in the accuracy denominator. On scored pairs, precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2TP / (2TP + FP + FN), false-match rate (FMR) = FP / (FP + TN), and false non-match rate (FNMR) = FN / (TP + FN).

TP counts genuine matches, TN counts impostor rejections, FP counts impostor matches and FN counts rejected genuine pairs.

[Detailed study and references](Face%20verification%20benchmark%20audit.md) · [NIST 1:1 face verification](https://pages.nist.gov/frvt/html/frvt11.html)

<!-- page -->
<!-- wide -->
## Model and pipeline comparison

Processing times are per warm pair. CPU % uses one logical core as 100%. Right/N counts correct decisions out of all attempts. Accuracy, coverage, precision, recall, F1, FMR and FNMR are percentages.

{{COMPARISON}}

A uses the 24-pair CALFW aligned profile for each encoder, with an interpolated p95. B measures the full routed policy on 64 test pairs from the stated dataset. The draw exercised review once on CALFW and zero times on XQLFW. A forced two-model review test measured 256/261 ms (p50/p95). C measures 32 sequential XQLFW HTTP comparisons with one process. The two C rows share that timing. B and C use nearest-rank p95.

CPU ms is user plus kernel time consumed by model-process threads. CPU % divides their CPU time by processing wall time. RSS is process resident memory (profile peak for A, maximum sampled RSS for B and C). Wt and Count cover encoder files, with count measured as network parameters or floating-point ONNX initializers. [Combined metrics CSV and error counts](../runs/verification-audit/mentor_combined_metrics.csv) · [Full variant metrics](../runs/verification-audit/metrics.csv)

<!-- page -->
## CPU processing and concurrent uploads

**Processing time is the main speed measure.** The timer starts as the worker begins reading and decoding the two uploads. It covers landmark detection, alignment or retry, embeddings, and the decision. Files are already parsed from the HTTP request at that point. Queue time is the server wait from admission to that start. Client time is the complete HTTP request and response from the caller's view.

Process CPU time counts all threads in the API worker during the processing window. For example, 600 CPU ms during 200 ms of elapsed processing is three logical cores on average, or 300% on the one-core scale. Other laptop apps can still slow elapsed time through contention. Their CPU time does not enter these figures.

### Final FaceTransformer API under load

{{HTTP}}

Requests were released together on localhost. Each replica runs one model comparison at a time and admits up to eight comparisons, including the active one. Two replicas were separate processes on separate ports. The client alternated requests between ports. The 32 test fixtures included 28 aligned and four fallback pairs. Width 1 used 32 one-request bursts. Other widths used 12 bursts each. p50 is the median. p95 is the 95th-percentile observation by nearest rank for accepted requests. Done/s is the median of completed requests per elapsed burst second.

With one worker, moving from one to eight simultaneous uploads kept processing p95 near 136 ms and increased client p95 from 153 to 887 ms. The queue accounted for most of the extra wait. At eight uploads, two replicas lowered client p95 to 573 ms while raising processing p95 to 166 ms. The two processes had to share the CPU but each had fewer requests waiting.

At 16 simultaneous uploads the single worker accepted 96 of 192 attempts. Two replicas accepted all 192. Read accepted/sent next to p95 because refused requests never reach inference. Every accepted route, cutoff, score and verdict was checked against the saved policy. The earlier 162 ms sequential median used a different fixture draw and runtime and remains in the audit.

### How to handle multiple requests

For a local operator, use one process and a short bounded queue. Additional requests can wait without running the same model concurrently. When the queue fills, return 503 and have the caller retry after a short delay. For repeated bursts, run two independent processes and route requests across them. Each process holds its own model in memory. Repeat this load test with your actual request pattern before choosing queue capacity or replica count.

[Concurrency summary](../runs/verification-audit/face_transformer_http_summary.csv) · [Per-request results](../runs/verification-audit/face_transformer_http_requests.csv)

<!-- page -->
## How the pipelines improved and where to use them

### Why the original pipeline added fallback and review

YuNet finds a face. The aligner maps its eyes, nose and mouth into the expected positions. AdaFace IR-101 scores the resulting crops. An image without one usable detection sends the pair to FaceNet on center crops. This helped because the original detector could leave difficult pairs unscored. CALFW went from 838 correct decisions with IR-101 alone to 854 with fallback. XQLFW went from 632 to 785.

The review stage uses EdgeFace only when the IR-101 score falls within 0.02 of its cutoff. Easy decisions keep the IR-101 result. This added two correct decisions on CALFW and five on XQLFW. The paired uncertainty intervals include zero. Keep review optional if its CPU cost matters or there is no clear gain in a fresh evaluation.

### Why FaceTransformer worked better on XQLFW

The final pipeline tries FaceMesh, YuNet, then Intel landmarks. If all three fail, it enlarges the central 80% of the image and retries. If a crop still cannot be aligned, FaceTransformer scores a center crop. The same verifier is used on both routes. The cutoffs are separate because aligned and raw crops give different score distributions.

On XQLFW the final pipeline aligned both images for 838 pairs and made 802 correct decisions there. It got another 34 right on the 36 center-crop pairs. FaceTransformer reached 836/874 versus 790/874 for the original review cascade. That gain combines a different verifier, better landmark coverage and separate route cutoffs. The fallback threshold used just two impostor calibration pairs and accepted two of six fallback impostor test pairs.

### Which setup fits which situation

| Situation | Setup and reason |
| --- | --- |
| Clear, single-face photos and a tight CPU budget | Start with a small encoder such as SFace. Its benchmarked aligned processing was fast. Measure capture failure and error rates before choosing its cutoff. |
| Age-gap photos in this study | IR-101 + FaceNet fallback led CALFW. EdgeFace review added two correct decisions. Check the exact checkpoint terms before using these weights outside the study. |
| Mixed-quality photos with difficult landmarks | FaceTransformer with landmark retries did best on XQLFW. Try alignment recovery before a raw crop because a well-aligned face provides a clearer comparison. |
| A wrong acceptance matters | When no clear face is present, request another photo or send the case to a person. Raw fallback can match background. The package check produced a match from two blank images. |
| A close score with good face crops | A second model is a targeted review option. If the review gain is small, a retake or manual review can be simpler. |

Fitting heads helped three of seven encoders on each dataset. FaceNet gained most, while IR-101 and ArcFace lost accuracy. SFace and AuraFace have Apache 2.0 weight releases. FaceTransformer is MIT-tagged with MS1M training provenance. The tested AdaFace, ArcFace and EdgeFace weights have restrictions. [Full model and checkpoint details](Face%20verification%20project%20and%20benchmark.md)

<!-- page -->
{{PLOTS}}

<!-- page -->
## Reproduce the results and run the API

| Path | Contents |
| --- | --- |
| `current/` | Calibration, evaluation, CPU benchmark and report tools |
| `runs/verification-audit/` | Metrics, timings, checksums and images of plots |
| `reports/` | Mentor report and study documentation |
| `local_api/` and `dist/` | Windows API source and downloadable package |
| `archive/` | Prior project and benchmark files |

### Verify the decisions

Run `py -3.11 current/replay_final.py` from the repository root. This recalculates FaceTransformer's thresholds and confusion counts from the released scalar scores. Expect 842/914 on CALFW and 836/874 on XQLFW. Fresh inference with the package dependencies reproduced all 874 XQLFW routes and decisions. Fresh profiling requires the published image datasets and recorded checkpoints. [Full reproduction instructions](Reproducibility%20and%20local%20API.md)

### Start the local API

With 64-bit Python 3.11 installed, extract the Windows ZIP or open `local_api/`. In that folder, run:

```powershell
.\Setup.cmd
.\Start.cmd
```

Open [the upload page](http://127.0.0.1:8000/). The result includes the score, cutoff, route, processing time and queue time. `/usage` gives process CPU time and resident memory. To start a second local replica, open another terminal and run `Start.cmd --port 8001`. The client or gateway must distribute requests across the ports.

The default limit is eight admitted comparisons per process. Set a lower limit with `Start.cmd --max-pending 4` if you prefer to refuse a burst sooner. Setup verifies published model hashes. The installed service runs offline on loopback. [API setup and endpoints](../local_api/README.md) · [Repository](https://github.com/Fighter-195/face-comparison)
