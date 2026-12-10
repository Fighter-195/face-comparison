# Face verification project and benchmark

## Results at a glance

The service compares two photos of a claimed identity. CALFW tests age differences. XQLFW tests image quality differences.

| Dataset | Best observed pipeline | Accuracy | False matches | Missed matches |
| --- | --- | --- | --- | --- |
| CALFW | AdaFace IR-101 + EdgeFace review + FaceNet fallback | 856/914 (93.65%) | 5 | 53 |
| XQLFW | FaceTransformer + landmark retry + center-crop fallback | 836/874 (95.65%) | 6 | 32 |

**Matched API test (48 new pairs/dataset):** FaceTransformer took **110.9 ms/pair** on CALFW and **123.0 ms/pair** on XQLFW (vs. **297.9 ms** and **283.5 ms** for AdaFace IR-101 + FaceNet).

The older **95.23%** was 5,714/6,000 on CALFW's ten folds (recalibrated per fold). Above, cutoffs are fixed and identities held out. Both CALFW (914) and XQLFW (874) test cohorts were reused across development iterations to select configurations, so both headline figures are exploratory—fresh inference reproduced all 874 XQLFW decisions on those same pairs, not new identities.

## How the test and cutoffs were set

| Dataset | Fit pairs | Calibration pairs | Test pairs | Cross-group pairs |
| --- | --- | --- | --- | --- |
| CALFW | 2,599 | 724 | 914 (742 genuine, 172 impostor) | 1,763 |
| XQLFW | 2,605 | 760 | 874 (695 genuine, 179 impostor) | 1,761 |

Each protocol has 6,000 pairs. Hashing `study-2026:` + identity puts buckets 0–54 in fit, 55–74 in calibration, and 75–99 in test (both endpoints must match). Since impostors cross groups more, test sets are ~80% genuine (always-accept: 81.18% CALFW, 79.52% XQLFW); read accuracy alongside coverage, FMR, and FNMR.

The main comparison table uses frozen encoders without fitted heads; fitted-head results (trained on fit pairs, frozen encoders) appear on p. 4. Calibration maximized recall minus FMR (ties to higher cutoff); test labels only counted decisions. Pretraining overlap is unknown.

### Metric definitions

Accuracy = (TP + TN) / all pairs (abstentions remain in denominator); Coverage = scored / all pairs. On scored pairs: precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2TP / (2TP + FP + FN), FMR = FP / (FP + TN), FNMR = FN / (TP + FN), balanced accuracy (scored) = (recall + TN / (TN + FP)) / 2. Balanced accuracy per attempt = (TP / all genuine + TN / all impostor) / 2 (100% coverage → both agree: 94.98% CALFW cascade, 96.02% XQLFW FaceTransformer).

<!-- page -->
<!-- wide -->
## Model and pipeline comparison

**Typical time** is the middle time (median) for a pair after the model has loaded. This is called warm processing. It covers reading both photos, finding and aligning faces, and making a decision. Right/N counts correct decisions out of all attempts. Accuracy, coverage, precision, recall, F1, FMR and FNMR are percentages.

{{COMPARISON}}

A: 24 aligned CALFW pairs/encoder. B: 64 test pairs/dataset (CALFW: 63 primary / 0 review / 1 fallback without review; 62 / 1 / 1 with EdgeFace review; XQLFW: 50 / 0 / 14 with 0 review calls, so XQLFW `238 B` vs `242 B` does not estimate review cost; forced two-model review = 256 ms). C: 32 XQLFW API calls, one at a time. `*` marks timing borrowed from the other dataset (`A*` on XQLFW; `C*` on CALFW FaceTransformer) and also applies to the CPU work, CPU cores, and Memory fields from that profile.

**CPU work** sums time across app threads, so multi-core work exceeds wait time; **CPU cores** (formerly 400% = ~4 cores) is average logical cores used. Memory is peak app RSS. Wt is encoder file size only (excludes shared YuNet 0.2 MiB, SFace 36.9 MiB, Intel 3.1 MiB / MediaPipe). Count is parameters/initializers in millions.

[Combined metrics and exact timings](../runs/verification-audit/mentor_combined_metrics.csv) · [Full variant metrics](../runs/verification-audit/metrics.csv)

<!-- page -->
## CPU processing and concurrent uploads

**Processing** is compare time (decode to decision); **Wait** is queue delay; **Total** is client wait (upload + reply). **p95** is 95th-percentile latency, distinct from accuracy (95.65%). **CPU work** (`process_time`) counts only the serving worker's threads; **CPU cores** = CPU work / processing time.

### Matched comparison of both released ZIPs (48 new pairs/dataset)

{{MATCHED}}

Both ZIPs received identical photo bytes for 48 previously untimed pairs per dataset. We warmed each API up and alternated the order of the two 24-pair blocks. The legacy ZIP used the local benchmark environment with PyTorch 2.11.0+cu128 running on CPU and OpenCV 4.13.0. FaceTransformer used OpenVINO 2025.4.1 and OpenCV 4.11.0. This compares the complete services with the tested environments. [Matched summary](../runs/verification-audit/matched_api_summary.csv) · [Matched request log](../runs/verification-audit/matched_api_requests.csv)

### Final FaceTransformer API under load

{{HTTP}}

Each copy runs one comparison and queues up to eight total (32 XQLFW pairs, 4 fallback; 32 single calls and 12 batches/load across two ports for two copies). At 8 uploads, queue wait raised total p95 from 153 to 887 ms (573 ms with two copies). At 16, one copy accepted 96/192 attempts (503 `Retry-After: 1`); two accepted 192/192. Use one process with a bounded queue for single-user work, or two replicas for bursts. [Concurrency summary](../runs/verification-audit/face_transformer_http_summary.csv) · [Per-request results](../runs/verification-audit/face_transformer_http_requests.csv)

**Historical runs (separate samples/harnesses):** **102 ms/pair** FaceTransformer XQLFW API (`n=32`, `3.2` cores, `348 ms` CPU); **162.1 ms/pair** offline FaceTransformer (`216.7 ms` p95, `n=96`, 90 aligned + 6 fallback; [Offline](../runs/verification-audit/XQLFW_face_transformer_timing.csv)); **242 ms/pair** offline IR-101 cascade (`n=64` CALFW: 63/0/1 without review, 62/1/1 with EdgeFace review; XQLFW had 0/64 reviews so 238 vs 242 ms does not estimate review cost; [Fallback](../runs/verification-audit/legacy_cascade_processing_fallback.csv) · [Review](../runs/verification-audit/legacy_cascade_processing_review.csv)); **396.2 ms/pair** original IR-101 HTTP (`n=4` burst=1 runs of 1 CALFW pair; [AdaFace](../runs/verification-audit/api_http_requests.csv)).

<!-- page -->
## How the pipelines improved and where to use them

### Why the original pipeline added fallback and review

YuNet finds a face. The aligner maps its eyes, nose and mouth into the expected positions. AdaFace IR-101 scores the resulting crops. An image without one usable detection sends the pair to FaceNet on center crops. This helped because the original detector could leave difficult pairs unscored. CALFW went from 838 correct decisions with IR-101 alone to 854 with fallback. XQLFW went from 632 to 785.

The review stage uses EdgeFace only when the IR-101 score falls within 0.02 of its cutoff. Easy decisions keep the IR-101 result. This added two correct decisions on CALFW and five on XQLFW. The paired uncertainty intervals include zero. Keep review optional if its CPU cost matters or there is no clear gain in a fresh evaluation.

### Why FaceTransformer worked better on XQLFW

The final pipeline tries FaceMesh, YuNet, then Intel landmarks on each photo independently. If all three fail, it enlarges the central 80% of that photo 2× and retries. If a photo still cannot be aligned, FaceTransformer takes a center crop of that photo (if only one photo fails—true for all 36 XQLFW and 6 CALFW fallback test pairs—the other photo keeps its aligned crop) and routes the pair to the separate `raw_fallback` cutoff because aligned and fallback pairs give different score distributions.

On XQLFW the final pipeline aligned both images for 838 pairs and made 802 correct decisions there. It got another 34 right on the 36 center-crop pairs. FaceTransformer reached 836/874 versus 790/874 for the original review cascade. That gain combines a different verifier, better landmark coverage and separate route cutoffs. The fallback threshold used just two impostor calibration pairs and accepted two of six fallback impostor test pairs.

### Which setup fits which situation

| Situation | Setup and reason |
| --- | --- |
| Clear, single-face photos and a tight CPU budget | Start with a small encoder such as SFace. Its benchmarked aligned processing was fast. Measure capture failure and error rates before choosing its cutoff. |
| Age-gap photos in this study | IR-101 + FaceNet fallback led CALFW. EdgeFace review added two correct decisions. Check the exact checkpoint terms before using these weights outside the study. |
| Mixed-quality photos with difficult landmarks | FaceTransformer with landmark retries did best on XQLFW. Try alignment recovery before a raw crop because a well-aligned face provides a clearer comparison. |
| A wrong acceptance matters | When no clear face is present, request another photo or send the case to a person. Raw fallback can match background. The package check produced a match from two blank images. |
| A close score with good face crops | A second model is a targeted review option. If the review gain is small, a retake or manual review can be simpler. |

Fitting heads helped three of seven encoders on each dataset. FaceNet gained most, while IR-101 and ArcFace lost accuracy. SFace and AuraFace have Apache 2.0 weight releases. FaceTransformer is MIT-tagged with MS1M training provenance. AdaFace (MSU license for commercial use), ArcFace (`buffalo_l`), and EdgeFace (`CC BY-NC-SA 4.0`) have noncommercial or license restrictions, and FaceNet's VGGFace2 weight redistribution terms remain unverified (code is MIT). [Full model and checkpoint details](Face%20verification%20project%20and%20benchmark.md)

<!-- page -->
{{PLOTS}}

<!-- page -->
## Reproduce the results and run the API

| Path | Contents |
| --- | --- |
| `current/` | Calibration, evaluation, CPU benchmark and report tools |
| `runs/verification-audit/` | Metrics, timings, checksums and images of plots |
| `reports/` | Mentor report and study documentation |
| `local_api/` and `dist/` | Windows API source and `dist/face-transformer-local-api.zip` |
| `archive/` | Prior project and benchmark files (`first_iteration/` in local dev root) |

### Verify the decisions

Run `py -3.11 current/replay_final.py` from the repository root. This recalculates FaceTransformer's thresholds and confusion counts from the released scalar scores. Expect 842/914 on CALFW and 836/874 on XQLFW. Fresh inference on those same 874 XQLFW pairs with the package dependencies reproduced all 874 routes and decisions (confirming runtime consistency, not generalization to new identities). Fresh profiling requires the published image datasets and recorded checkpoints. [Full reproduction instructions](Reproducibility%20and%20local%20API.md)

### Start the local API

With 64-bit Python 3.11 installed, extract `dist/face-transformer-local-api.zip` or open `local_api/`. In PowerShell inside that folder, run (`.\Setup.cmd` requires internet access to install Python packages and download ~310 MB of 7 hash-verified model files; after setup, the service runs offline on loopback):

```powershell
.\Setup.cmd
.\Start.cmd
```

Open `http://127.0.0.1:8000/` ([the upload page](http://127.0.0.1:8000/)). The result includes the score, cutoff, route, processing time and queue time. `/usage` gives process CPU time and resident memory. To start a second local replica, open another terminal and run `.\Start.cmd --port 8001`. The client or gateway must distribute requests across the ports.

The default limit is eight admitted comparisons per process. Set a lower limit with `.\Start.cmd --max-pending 4` if you prefer to refuse a burst sooner. Setup verifies published model hashes. [API setup and endpoints](../local_api/README.md) · [Repository](https://github.com/Fighter-195/face-comparison)

TP counts genuine matches, TN counts impostor rejections, FP counts impostor matches and FN counts rejected genuine pairs. [Detailed study and references](Face%20verification%20benchmark%20audit.md) · [NIST 1:1 face verification](https://pages.nist.gov/frvt/html/frvt11.html)
