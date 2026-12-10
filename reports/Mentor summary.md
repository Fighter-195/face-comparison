# Face verification project and benchmark

## Results at a glance

The project compares two images for one-to-one face verification. CALFW tests age differences. XQLFW tests differences in image quality. The benchmark starts with standalone encoders, then measures whether review, fallback and improved alignment help.

| Dataset | Best observed pipeline | Accuracy | False matches | Missed matches |
| --- | --- | --- | --- | --- |
| CALFW | AdaFace IR-101 + EdgeFace review + FaceNet fallback | 856/914 (93.65%) | 5 | 53 |
| XQLFW | FaceTransformer + landmark retry + center-crop fallback | 836/874 (95.65%) | 6 | 32 |

The original three-stage pipeline scored 790/874 (90.39%) on XQLFW. The FaceTransformer upgrade gained 46 correct decisions on the same pairs. Earlier experiments used this cohort, so the gain remains exploratory. The earlier **95.23%** result was 5,714/6,000 on CALFW with ten published folds. Each fold's cutoff was calibrated on the other nine. The study below uses one calibration partition and new identities in the test partition.

## How the test and thresholds were set

| Dataset | Fit | Calibration | Test | Cross-group pairs excluded |
| --- | --- | --- | --- | --- |
| CALFW | 2,599 | 724 | 914 (742 genuine, 172 impostor) | 1,763 |
| XQLFW | 2,605 | 760 | 874 (695 genuine, 179 impostor) | 1,761 |

Each public protocol contains 6,000 pairs. The study hashes each person's identity into a fixed group using SHA-256 and the seed string `study-2026:`. Hash buckets 0–54 go to fit, 55–74 to calibration and 75–99 to test. Those shares are for people. A pair enters a split only when both identities belong to it. Impostor pairs involve two people, so more of them cross group boundaries.

The optional trainable embedding head uses fit pairs while the pretrained encoder stays frozen. Cutoff selection uses the calibration pairs to maximize genuine recall minus false-match rate. Ties use the higher cutoff. After freezing the settings, a test score at or above the cutoff is a match. The test labels are used to count decisions. Unknown overlap with encoder pretraining and reuse of the test cohorts limit the claims.

Accuracy means correct decisions divided by **all** test pairs. An abstention contributes zero correct decisions. Precision, recall, F1 and false-match and missed-match rates describe scored pairs. Coverage shows how many attempts were scored. This keeps a model from looking stronger just because it skipped difficult inputs.

[Detailed benchmark methods and references](Face%20verification%20benchmark%20audit.md) · [NIST 1:1 face verification](https://pages.nist.gov/frvt/html/frvt11.html)

<!-- page -->
## CALFW results

Accuracy uses the same 914 test pairs for every row. The seven single-encoder baselines use the original alignment path. Additional rows show the effect of fallback, review and the newer FaceTransformer pipeline.

{{CALFW}}

FaceNet fallback lifted AdaFace IR-101 from 91.68% to 93.44% by scoring the attempts it previously skipped. Adding EdgeFace review moved the result to 93.65%, a difference of two correct decisions. The approximate paired interval for the review gain spans zero. On CALFW, FaceTransformer used its calibrated **0.792** cutoff on both routes because all 724 calibration pairs were aligned.

### How to calculate the metrics

| Metric | Calculation |
| --- | --- |
| Accuracy and coverage | Accuracy = (TP + TN) / all test pairs. Coverage = scored / all test pairs. |
| Precision and recall | Precision = TP / (TP + FP). Recall = TP / (TP + FN), among scored pairs. |
| F1 | 2 × precision × recall / (precision + recall). |
| False-match rate (FMR) | FP / (FP + TN), using scored impostor pairs. |
| False non-match rate (FNMR) | FN / (TP + FN), using scored genuine pairs. |

TP is an accepted genuine pair. TN is a rejected impostor pair. FP is an accepted impostor pair and FN is a rejected genuine pair. An abstention is counted separately. The linked tables also provide class coverage, per-attempt error rates and applicable ROC AUC and EER.

[All tested settings and error counts](../runs/verification-audit/metrics.csv) · [Published-fold metrics](../runs/verification-audit/fold_metrics.csv)

<!-- page -->
## XQLFW results

Every accuracy uses all 874 test attempts. The FaceTransformer landmark chain tries FaceMesh, YuNet (confidence 0.85), then Intel landmarks. If alignment fails, it retries on the central 80% enlarged 2× with YuNet confidence lowered to 0.65. If either image still requires a center crop, the pair uses the fallback cutoff.

{{XQLFW}}

With YuNet and the SFace encoder, 690 pairs were scored and 596 were correct, giving 68.19% end-to-end accuracy. That number measures the paired verification pipeline. The same detector fed the original IR-101 review pipeline, which gave 637 correct aligned decisions and another 153 correct decisions through FaceNet fallback, for 790 total.

FaceTransformer scored all 874 pairs. Alignment gave 802 correct decisions on 838 pairs. Fallback gave 34 on 36 pairs. Its cutoff used 23 calibration pairs, including two impostor pairs. On test it accepted two of six fallback impostor pairs.

The earlier API's 0.227 cutoff was calibrated for IR-101. On the same 690 aligned XQLFW pairs, median impostor similarity was −0.004 with IR-101 and 0.719 with FaceTransformer. The new pipeline's scores needed their own cutoff.

### What the model comparison covers

The study tested fitted heads, score fusion, review bands, alternate landmarks and raw fallback on frozen encoders. With the same SFace verifier, replacing YuNet landmarks with Intel lowered accuracy from 68.19% to 64.30% and reduced false matches from six to one. AdaFace and matched InsightFace ArcFace weights carry research-use restrictions. EdgeFace's matched weights are noncommercial. SFace and AuraFace have Apache 2.0 releases. FaceTransformer is MIT-tagged and lists MS1M training provenance. FaceNet's exact weight redistribution grant was unverified.

Fitting the small head improved three of seven encoders on each dataset. FaceNet gained the most, rising from 78.67% to 82.49% on CALFW and from 62.47% to 66.13% on XQLFW. IR-101 and ArcFace both slipped on both datasets.

[Model and checkpoint details](Face%20verification%20project%20and%20benchmark.md) · [FaceTransformer route evidence](../runs/verification-audit/XQLFW_face_transformer_verified.csv)

<!-- page -->
{{PLOTS}}

<!-- page -->
## CPU time, model size and memory

The original profiles use the same CPU and CALFW fixtures, with JPEG bytes read into memory ahead of timing. The warm timings include decode, preprocessing and inference. Load is elapsed encoder initialization. Warm p50 is the median and p95 is the time within which 95% of warm requests finished. CPU usage is normalized to all 16 logical cores. Peak RSS is resident memory for the profiled process.

{{CPU}}

FaceTransformer full-pipeline timing on XQLFW used 48 distinct pairs twice after warm-up. Median was **162.1 ms**, p95 **216.7 ms** and mean process CPU time **591.5 ms** per attempt across threads. The encoder is **253.3 MiB** with **63.22 million floating-point ONNX initializer elements**. A separate package smoke test measured **5.05 s** to initialize the pipeline and **806 MiB** peak process RSS after one HTTP comparison.

### What concurrent uploads changed

The original IR-101 and FaceNet localhost API serialized model calls with one lock. Looking at one and sixteen simultaneous requests shows the effect on client latency.

| Original API route | Client p95, 1 request | Client p95, 16 requests |
| --- | --- | --- |
| AdaFace IR-101 aligned | 422 ms | 5,840 ms |
| FaceNet fallback | 114 ms | 1,641 ms |

The client time includes upload, waiting and response. Model-processing time barely changed across the bursts. Four bursts per width give 4 requests at width 1 and 64 at width 16 for each route, using one representative pair per route.

[Full CPU and memory profiles](../runs/verification-audit/cpu_profile.csv) · [HTTP burst results](../runs/verification-audit/api_http_bursts.csv) · [Individual HTTP requests](../runs/verification-audit/api_http_requests.csv) · [FaceTransformer smoke test](../runs/verification-audit/face_transformer_api_smoke.json) · [Hardware](../runs/verification-audit/hardware.json)

<!-- page -->
## Reproduce the study and run the API

| Path | Contents |
| --- | --- |
| `current/` | Dataset, calibration, evaluation and plotting scripts |
| `runs/verification-audit/` | Metrics, scalar score evidence, plots and checkpoint hashes |
| `reports/` | Mentor report, complete benchmark and detailed audit |
| `local_api/` and `dist/` | Source and downloadable Windows API package |
| `archive/` | Earlier project and benchmark files |

### Confirm the final scores

Run `py -3.11 current/replay_final.py` from the checkout root. It recomputes both route cutoffs and checks the confusion counts from the saved calibration and test scores. Expected results are 842/914 for FaceTransformer on CALFW and 836/874 on XQLFW. This is a replay of saved scores. To start from images, restore the published dataset files and exact checkpoints, then follow the full reproduction guide. The workspace runner offers `verify`, `scores`, `face-transformer` and `latency` modes.

### Start the FaceTransformer API

On Windows with 64-bit Python 3.11 installed, extract the package ZIP or open `local_api/` in the checkout. Run the following in that folder.

```powershell
.\Setup.cmd
.\Start.cmd
```

Setup downloads the hash-verified weights from their publishers. The app runs offline on loopback. Open [the upload page](http://127.0.0.1:8000/) to compare two photos. The server returns the verdict, cosine score, cutoff, route and timing. Use `/health` for active cutoffs, `/usage` for startup and memory, or `/docs` for the HTTP interface. Fresh inference with the package dependencies reproduced all 874 XQLFW routes and verdicts.

### What still needs independent testing

The benchmark shows results on two public pair lists. A release test needs a new cohort, representative capture conditions, independently measured live-service load and a liveness assessment. A fallback may compare background when landmarks are missing. In a package check, two blank images returned a fallback match. The small fallback impostor sample limits confidence in that route's error rate.

[Full reproduction instructions](Reproducibility%20and%20local%20API.md) · [API package guide](../local_api/README.md) · [GitHub repository](https://github.com/Fighter-195/face-comparison)
