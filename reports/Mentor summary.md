# Face verification project and benchmark

## Results at a glance

The service compares two photos of a claimed identity. CALFW tests age differences. XQLFW tests image quality differences.

| Dataset | Best observed pipeline | Accuracy | False matches | Missed matches |
| --- | --- | --- | --- | --- |
| CALFW | AdaFace IR-101 + EdgeFace review + FaceNet fallback | 856/914 (93.65%) | 5 | 53 |
| XQLFW | FaceTransformer + landmark retry + center-crop fallback | 836/874 (95.65%) | 6 | 32 |

**FaceTransformer took about a tenth of a second per pair (102 ms)** with one comparison at a time and the app ready.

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

<!-- page -->
<!-- wide -->
## Model and pipeline comparison

**Typical time** is the middle time (median) for a pair after the model has loaded. This is called warm processing. It covers reading both photos, finding and aligning faces, and making a decision. Right/N counts correct decisions out of all attempts. Accuracy, coverage, precision, recall, F1, FMR and FNMR are percentages.

{{COMPARISON}}

A uses 24 aligned CALFW pairs for each encoder. B uses 64 test pairs from the stated dataset and measures the whole pipeline. Review ran once in the CALFW sample and zero times in the XQLFW sample. Running both review models every time took 256 ms typically. C uses 32 XQLFW comparisons through the API, one at a time. Both C rows share that timing.

**CPU work** adds up time across the app's threads. Several cores can work at once, so this can exceed the time you wait. **CPU cores** shows how many logical cores' worth of work the app averaged. The older 400% label meant about four cores. Memory is the highest recorded for the app. Wt is encoder file size. Count is the number of parameters or stored values, in millions.

[Combined metrics and exact timings](../runs/verification-audit/mentor_combined_metrics.csv) · [Full variant metrics](../runs/verification-audit/metrics.csv)

<!-- page -->
## CPU processing and concurrent uploads

**Processing** is the time the app spends comparing the photos. **Wait** is time in the app's queue before it starts comparing. **Total** is the caller's wait from sending both photos to receiving the result, including upload and reply.

For one comparison at a time, FaceTransformer averaged about **3.2 CPU cores** and **348 ms of CPU work** per pair. The cores worked at the same time, so the typical processing time you wait for was **102 ms**. The CPU work figure counts only the app's own process.

**p95** describes the slower requests. A total p95 of 887 ms means about 95% of completed requests in that test finished within 887 ms. The model's 95.65% accuracy describes how often it made the right decision.

### Final FaceTransformer API under load

{{HTTP}}

Each app copy can run one comparison at a time and take up to eight comparisons including the active one. We sent requests together on the same laptop. The test used 32 pairs, including four fallback pairs. We ran 32 single requests and 12 batches at each other load level. For two copies, we split the requests between their two ports. The raw results record the percentile and throughput calculations.

With one app copy, eight uploads at once kept the slower processing time near 136 ms. The slower total time rose from 153 ms to 887 ms because the uploads waited in line. Using two copies brought the total down to 573 ms at the same load. The two copies shared the CPU and each had a shorter line.

With 16 uploads at once, one copy accepted 96 of 192 attempts. Two copies accepted all 192. The reported times use accepted requests. We checked each accepted result against the saved benchmark.

### How to handle multiple requests

For a local operator, use one process and a short bounded queue. Additional requests can wait without running the same model concurrently. When the queue fills, return 503 and have the caller retry after a short delay. For repeated bursts, run two independent processes and route requests across them. Each process holds its own model in memory. Repeat this load test with your actual request pattern before choosing queue capacity or replica count.

[Concurrency summary](../runs/verification-audit/face_transformer_http_summary.csv) · [Per-request results](../runs/verification-audit/face_transformer_http_requests.csv)

**Where the earlier 400 ms came from.** The original AdaFace IR-101 HTTP service took **396.2 ms per comparison** on the aligned route (median of four runs of the same CALFW pair). Page 2's **242 ms per comparison** is the median for 64 CALFW pairs run one at a time in a separate cascade test. FaceTransformer's **102 ms per comparison** is the median for 32 XQLFW uploads. [Original AdaFace request log](../runs/verification-audit/api_http_requests.csv)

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

TP counts genuine matches, TN counts impostor rejections, FP counts impostor matches and FN counts rejected genuine pairs. [Detailed study and references](Face%20verification%20benchmark%20audit.md) · [NIST 1:1 face verification](https://pages.nist.gov/frvt/html/frvt11.html)
