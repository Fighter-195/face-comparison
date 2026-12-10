# Face verification project and benchmark

## Executive summary

This project built a CPU face verification service, upgraded its recognizer and tested seven encoders plus review and fallback policies on public age-gap and image-quality benchmarks. The service compares a submitted image with a claimed identity's reference image.

The main comparison fits optional embedding heads and calibrates thresholds separately on CALFW and XQLFW. Each dataset has its own held-out test identities. The same test pairs and metric definitions apply to every configuration within a dataset.

**CALFW, original comparison.** AdaFaceIR101 + EdgeFace review + FaceNet fallback led at the balanced operating point with **93.65% accuracy** on 914 test pairs, 100.00% coverage, 2.91% FMR and 7.14% FNMR.
**XQLFW, original comparison.** AdaFaceIR101 + EdgeFace review + FaceNet fallback led at the balanced operating point with **90.39% accuracy** on 874 test pairs, 100.00% coverage, 10.06% FMR and 9.50% FNMR.

Accuracy is the fraction of all held-out pairs given a correct decision. An abstention earns zero credit. The study target is 95% by this definition. The original comparison above missed the target on both datasets. Later detector and verifier experiments appear below.

**XQLFW follow-up.** FaceTransformer with landmark retry and separate aligned and raw cutoffs made **836 correct decisions out of 874 (95.65%)** at full coverage. It accepted 6 impostor pairs and missed 32 genuine matches. This is an exploratory replay on a test cohort used in earlier experiments.

### Final pipeline comparison


| Dataset | Configuration | Correct / all pairs | Accuracy | False matches | Missed matches |
| --- | --- | --- | --- | --- | --- |
| CALFW | IR-101 + EdgeFace review + FaceNet fallback | 856/914 | 93.65% | 5 | 53 |
| CALFW | FaceTransformer + landmark retry + raw fallback | 842/914 | 92.12% | 9 | 63 |
| XQLFW | IR-101 + EdgeFace review + FaceNet fallback | 790/874 | 90.39% | 18 | 66 |
| XQLFW | FaceTransformer + landmark retry + raw fallback | 836/874 | 95.65% | 6 | 32 |

The original cascade gave the highest observed accuracy on CALFW. FaceTransformer with landmark retry gave the highest observed accuracy on XQLFW and crossed 95% there. The final local API package uses the FaceTransformer XQLFW settings. The earlier IR-101 and FaceNet service supplies the historical concurrency measurements.

On CALFW, all 724 calibration pairs had aligned faces. FaceTransformer therefore used its aligned cutoff of 0.792 on both routes. That rule was fixed before applying it to the six raw-route test pairs.

## 1. From baseline to service

The starting pipeline used AdaFace IR-18 WebFace4M. YuNet detects faces and the OpenCV SFace aligner uses facial landmarks to produce a standardized crop. The encoder produces an embedding, a vector representing the face. Cosine similarity compares the two unit vectors. A score at or above the calibrated cutoff produces a match.

IR-101 WebFace4M replaced IR-18 as the higher-capacity encoder. The original service added FaceNet VGGFace2 center-crop fallback whenever YuNet found zero or multiple faces in either image. EdgeFace was then tested as a secondary scorer near the cutoff. The local FastAPI service exposes the decision, similarity and runtime metrics. A raw center crop can contain zero or several faces, which limits what a fallback match establishes.

## 2. Evaluation practice

**Biometrics.** ISO/IEC 19795-1 frames biometric testing around measured error rates and throughput, documented protocols, and the limits of applicability. NIST FRTE reports false non-match rates at specified false-match operating points. This study reports both error rates, their denominators and pair coverage. Accuracy alone can hide either false acceptances or unscored attempts. The local protocol uses these principles as guidance. [ISO/IEC 19795-1](https://www.iso.org/standard/73515.html) · [NIST FRTE 1:1](https://pages.nist.gov/frvt/html/frvt11.html)

**Public benchmarks.** CALFW stresses age differences. XQLFW stresses differences in image quality. Their published pair protocols are appropriate for comparison to published scores when preprocessing, evaluation folds and metric definitions are disclosed. In the historical CALFW result, each fold used thresholds fitted on the other nine folds. [CALFW paper](https://arxiv.org/abs/1708.08197) · [XQLFW paper](https://arxiv.org/abs/2108.10290)

**Performance.** Compare the models on identical inputs, hardware and thread settings. Measure startup, warm processing and service latency under stated load separately. Percentile latency and throughput depend on the workload. The local measurements below use the reported fixtures and burst pattern. [MLPerf Inference rules and scenarios](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)

## 3. Models and exact checkpoints

| Encoder | Role or checkpoint | Weight terms |
| --- | --- | --- |
| AdaFace IR-18 | WebFace4M baseline | Research use |
| AdaFace IR-101 | WebFace4M capacity upgrade | Research use |
| FaceNet | InceptionResnetV1 VGGFace2 and raw fallback | Exact weight redistribution grant unverified |
| EdgeFace | XS Gamma 0.6 compact encoder | CC BY-NC-SA 4.0 for the matched release |
| AuraFace | AuraFace v1, ArcFace-style objective | Apache 2.0 weight release |
| SFace | OpenCV Zoo 2021dec encoder | Apache 2.0 model directory |
| ArcFace | InsightFace buffalo_l w600k_r50 | Noncommercial research weight terms |

Code terms and weight terms are tracked separately. Further candidates include Idiap HyperFace IR-50, lightweight GhostFaceNets and larger CVLFace backbones. [AdaFace](https://github.com/mk-minchul/AdaFace) · [EdgeFace](https://huggingface.co/Idiap/EdgeFace-XS-GAMMA) · [AuraFace](https://huggingface.co/fal/AuraFace-v1) · [OpenCV SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) · [InsightFace](https://github.com/deepinsight/insightface) · [HyperFace](https://huggingface.co/Idiap/HyperFace-50k-StyleGAN) · [GhostFaceNets](https://github.com/HamadYA/GhostFaceNets) · [CVLFace](https://github.com/mk-minchul/CVLface)

## 4. Same-dataset fitting, calibration and testing

Within each dataset, strip the image index from the filename to recover the identity label. Hash `study-2026:{identity}` with SHA-256, take the first four bytes as an unsigned big-endian integer and reduce modulo 100. Buckets 0–54 go to fit, 55–74 to calibration and 75–99 to test. Retain a pair in a partition only if both people land in that partition. The nominal 55/20/25 shares apply to identities, so the pair counts differ. A genuine pair has one identity, while an impostor pair requires two identities to land in the same partition.

Fit the optional diagonal embedding head using fit pairs and keep the encoder frozen. Choose each model's cutoff once on calibration pairs. Freeze the settings and score the test pairs. Exclude pairs that cross groups. No test identity supplies fit or calibration pairs. This separation applies to the local study. Potential overlap with encoder pretraining is unknown.

For the main comparison, choose the calibration cutoff that maximizes genuine recall minus the false-match rate. Evaluate the unique scored calibration cosines and the reject-all operating point. A score equal to the cutoff is accepted. Use the highest cutoff when candidates tie. This gives both scored classes equal weight during calibration. Freeze the resulting configuration before measuring test accuracy. Legacy cascades fit individual route cutoffs using this rule. Newer fused policies fit one cutoff to the combined score.

## 5. Held-out results by dataset


| Dataset | Fit pairs | Calibration pairs | Test pairs | Cross-group pairs |
| --- | --- | --- | --- | --- |
| CALFW | 2599 | 724 | 914 | 1763 |
| XQLFW | 2605 | 760 | 874 | 1761 |

### CALFW

| Configuration | Correct / all pairs | Accuracy | Coverage | Precision | Recall | F1 | False-match rate | False non-match rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AdaFaceIR101 + EdgeFace review + FaceNet fallback | 856/914 | 93.65% | 100.00% | 99.28% | 92.86% | 95.96% | 2.91% | 7.14% |
| AdaFaceIR101 + FaceNet fallback | 854/914 | 93.44% | 100.00% | 99.42% | 92.45% | 95.81% | 2.33% | 7.55% |
| EdgeFace + IR-101 review + raw fallback | 846/914 | 92.56% | 100.00% | 99.27% | 91.51% | 95.23% | 2.91% | 8.49% |
| ArcFace + raw FaceNet fallback | 845/914 | 92.45% | 100.00% | 99.12% | 91.51% | 95.16% | 3.49% | 8.49% |
| ArcFace + IR-101 fusion | 839/914 | 91.79% | 97.70% | 99.56% | 92.97% | 96.15% | 1.79% | 7.03% |
| AdaFaceIR101 | 838/914 | 91.68% | 97.70% | 99.85% | 92.55% | 96.06% | 0.60% | 7.45% |
| ArcFace | 836/914 | 91.47% | 97.70% | 99.12% | 92.97% | 95.94% | 3.57% | 7.03% |
| ArcFace + fitted head | 835/914 | 91.36% | 97.70% | 99.55% | 92.41% | 95.85% | 1.79% | 7.59% |
| AdaFaceIR101 + fitted head | 834/914 | 91.25% | 97.70% | 100.00% | 91.86% | 95.76% | 0.00% | 8.14% |
| EdgeFace fast path + IR-101 review | 834/914 | 91.25% | 97.70% | 99.26% | 92.55% | 95.79% | 2.98% | 7.45% |
| EdgeFace fast path + ArcFace review | 830/914 | 90.81% | 97.70% | 98.82% | 92.41% | 95.51% | 4.76% | 7.59% |
| AdaFace + fitted head | 821/914 | 89.82% | 97.70% | 98.37% | 91.59% | 94.86% | 6.55% | 8.41% |
| EdgeFace | 815/914 | 89.17% | 97.70% | 98.94% | 90.21% | 94.37% | 4.17% | 9.79% |
| SFace fast path + AuraFace review | 814/914 | 89.06% | 97.70% | 98.07% | 90.90% | 94.35% | 7.74% | 9.10% |
| AuraFace + SFace review | 812/914 | 88.84% | 97.70% | 97.35% | 91.31% | 94.23% | 10.71% | 8.69% |
| EdgeFace + fitted head | 811/914 | 88.73% | 97.70% | 98.79% | 89.79% | 94.08% | 4.76% | 10.21% |
| AuraFace | 810/914 | 88.62% | 97.70% | 97.63% | 90.76% | 94.07% | 9.52% | 9.24% |
| SFace + fitted head | 804/914 | 87.96% | 97.70% | 98.04% | 89.52% | 93.58% | 7.74% | 10.48% |
| AdaFace | 804/914 | 87.96% | 97.70% | 99.23% | 88.41% | 93.51% | 2.98% | 11.59% |
| SFace | 803/914 | 87.86% | 97.70% | 97.74% | 89.66% | 93.53% | 8.93% | 10.34% |
| AuraFace + fitted head | 780/914 | 85.34% | 97.70% | 97.81% | 86.34% | 91.72% | 8.33% | 13.66% |
| FaceNet + fitted head | 754/914 | 82.49% | 97.70% | 96.96% | 83.45% | 89.70% | 11.31% | 16.55% |
| FaceNet | 719/914 | 78.67% | 97.70% | 97.42% | 78.07% | 86.68% | 8.93% | 21.93% |

![CALFW score distributions](../runs/verification-audit/CALFW-similarities.png)

The horizontal axis is cosine similarity, from −1 to 1. The vertical axis is the percentage of scored pairs of that class in each bin. The dashed line is the cutoff chosen on the separate calibration split. The dotted line marks the stricter calibration setting.

[CALFW threshold sweep](../runs/verification-audit/CALFW-threshold-sweep.png) · [CALFW ROC and error trade-off](../runs/verification-audit/CALFW-operating-curves.png)

### XQLFW

| Configuration | Correct / all pairs | Accuracy | Coverage | Precision | Recall | F1 | False-match rate | False non-match rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AdaFaceIR101 + EdgeFace review + FaceNet fallback | 790/874 | 90.39% | 100.00% | 97.22% | 90.50% | 93.74% | 10.06% | 9.50% |
| AdaFaceIR101 + FaceNet fallback | 785/874 | 89.82% | 100.00% | 97.20% | 89.78% | 93.34% | 10.06% | 10.22% |
| EdgeFace + IR-101 review + raw fallback | 778/874 | 89.02% | 100.00% | 99.18% | 86.91% | 92.64% | 2.79% | 13.09% |
| ArcFace + raw FaceNet fallback | 769/874 | 87.99% | 100.00% | 99.33% | 85.47% | 91.88% | 2.23% | 14.53% |
| EdgeFace fast path + ArcFace review | 666/874 | 76.20% | 78.95% | 98.88% | 96.71% | 97.78% | 4.20% | 3.29% |
| ArcFace | 655/874 | 74.94% | 78.95% | 99.42% | 94.15% | 96.71% | 2.10% | 5.85% |
| ArcFace + IR-101 fusion | 655/874 | 74.94% | 78.95% | 99.04% | 94.52% | 96.73% | 3.50% | 5.48% |
| ArcFace + fitted head | 647/874 | 74.03% | 78.95% | 98.65% | 93.42% | 95.96% | 4.90% | 6.58% |
| EdgeFace fast path + IR-101 review | 643/874 | 73.57% | 78.95% | 99.41% | 91.96% | 95.54% | 2.10% | 8.04% |
| EdgeFace + fitted head | 640/874 | 73.23% | 78.95% | 97.70% | 93.05% | 95.32% | 8.39% | 6.95% |
| EdgeFace | 635/874 | 72.65% | 78.95% | 98.05% | 91.77% | 94.81% | 6.99% | 8.23% |
| AdaFaceIR101 | 632/874 | 72.31% | 78.95% | 99.00% | 90.31% | 94.46% | 3.50% | 9.69% |
| AdaFaceIR101 + fitted head | 626/874 | 71.62% | 78.95% | 98.59% | 89.58% | 93.87% | 4.90% | 10.42% |
| AdaFace | 614/874 | 70.25% | 78.95% | 96.27% | 89.58% | 92.80% | 13.29% | 10.42% |
| SFace + fitted head | 599/874 | 68.54% | 78.95% | 98.72% | 84.46% | 91.03% | 4.20% | 15.54% |
| SFace | 596/874 | 68.19% | 78.95% | 98.71% | 83.91% | 90.71% | 4.20% | 16.09% |
| AdaFace + fitted head | 586/874 | 67.05% | 78.95% | 94.93% | 85.56% | 90.00% | 17.48% | 14.44% |
| FaceNet + fitted head | 578/874 | 66.13% | 78.95% | 94.48% | 84.46% | 89.19% | 18.88% | 15.54% |
| SFace fast path + AuraFace review | 577/874 | 66.02% | 78.95% | 99.10% | 80.07% | 88.57% | 2.80% | 19.93% |
| FaceNet | 546/874 | 62.47% | 78.95% | 95.90% | 76.97% | 85.40% | 12.59% | 23.03% |
| AuraFace + SFace review | 523/874 | 59.84% | 78.95% | 94.39% | 73.86% | 82.87% | 16.78% | 26.14% |
| AuraFace | 481/874 | 55.03% | 78.95% | 94.47% | 65.63% | 77.45% | 14.69% | 34.37% |
| AuraFace + fitted head | 453/874 | 51.83% | 78.95% | 92.12% | 61.97% | 74.10% | 20.28% | 38.03% |

![XQLFW score distributions](../runs/verification-audit/XQLFW-similarities.png)

The horizontal axis is cosine similarity, from −1 to 1. The vertical axis is the percentage of scored pairs of that class in each bin. The dashed line is the cutoff chosen on the separate calibration split. The dotted line marks the stricter calibration setting.

[XQLFW threshold sweep](../runs/verification-audit/XQLFW-threshold-sweep.png) · [XQLFW ROC and error trade-off](../runs/verification-audit/XQLFW-operating-curves.png)

### How to calculate and compare the metrics

A genuine pair contains the same identity. An impostor pair contains two identities. Accepting a genuine pair is a true positive (TP). Rejecting an impostor pair is a true negative (TN). Accepting an impostor is a false positive (FP). Rejecting a genuine pair is a false negative (FN). A pair with no decision is an abstention. Count it by class before computing the rates.

| Metric | Formula |
| --- | --- |
| Accuracy | (TP + TN) / all held-out pairs |
| Coverage | scored pairs / all pairs |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 | 2 TP / (2 TP + FP + FN) |
| FMR | FP / (FP + TN) |
| FNMR | FN / (FN + TP) |
| Specificity | TN / (TN + FP) |
| Balanced accuracy on scored pairs | (Recall + Specificity) / 2 |
| Balanced correct per attempt | Mean of TP / all genuine pairs and TN / all impostor pairs |
| Genuine and impostor coverage | Scored pairs of that class / all pairs of that class |
| False matches per impostor attempt | FP / all impostor pairs |
| Missed match or abstention per genuine attempt | (FN + genuine abstentions) / all genuine pairs |
| ROC AUC | Area under the recall-versus-FMR curve as the cutoff changes |
| Average precision | Sum of precision × increase in recall across score thresholds |
| Equal-error rate | Interpolated rate where FMR equals FNMR |

### Worked example and ranking

Frozen ArcFace on XQLFW accepted 515 genuine pairs and rejected 140 impostor pairs correctly. It had 3 false matches, 32 false non-matches and 184 abstentions. Its accuracy is 655 / 874 = 74.94%. Its coverage is 690 / 874 = 78.95%. Its FMR is 3 / (3 + 140) = 2.10%. Precision, recall, F1, FMR and FNMR describe decisions on scored pairs. Coverage shows how often the system reached a decision.

The held-out splits contain 742 genuine and 172 impostor pairs for CALFW and 695 genuine and 179 impostor pairs for XQLFW. Always accepting would score 100% FMR. Read accuracy alongside FMR and FNMR when comparing systems. This is especially important when there are more genuine than impostor pairs.

The detailed tables give class coverage, confusion counts, specificity, ROC AUC, average precision and interpolated equal-error rate where a continuous score exists. Precision depends on the test class mix. Zero observed false matches is a count on this sample. All model rankings use the same held-out pairs within a dataset. The project used those test sets in earlier analyses, so the rankings remain exploratory.

[Technical appendix, including confusion counts and the stricter operating point](../runs/verification-audit/metrics.csv)

### How much did EdgeFace review add?


| Dataset | Configuration | Accuracy | Abstentions | False matches | Missed matches |
| --- | --- | --- | --- | --- | --- |
| CALFW | AdaFaceIR101 | 91.68% | 21 | 1 | 54 |
| CALFW | AdaFaceIR101 | 91.25% | 21 | 0 | 59 |
| CALFW | AdaFaceIR101 + FaceNet fallback | 93.44% | 0 | 4 | 56 |
| CALFW | AdaFaceIR101 + EdgeFace review + FaceNet fallback | 93.65% | 0 | 5 | 53 |
| XQLFW | AdaFaceIR101 | 72.31% | 184 | 5 | 53 |
| XQLFW | AdaFaceIR101 | 71.62% | 184 | 7 | 57 |
| XQLFW | AdaFaceIR101 + FaceNet fallback | 89.82% | 0 | 18 | 71 |
| XQLFW | AdaFaceIR101 + EdgeFace review + FaceNet fallback | 90.39% | 0 | 18 | 66 |

Fallback attempts to recover pairs that failed detection. EdgeFace review re-scores certain pairs that already have aligned faces. On CALFW, review reduced missed matches by three and added one false match. On XQLFW, it reduced missed matches by five and kept the false-match count at 18. A false match can accept the wrong person. A missed match can block the right person. An abstention can trigger a retake or manual review.


| Dataset | Gain over IR-101 with FaceNet fallback | Approximate 95% interval |
| --- | --- | --- |
| CALFW | +0.22 pp | -0.35 to +0.72 pp |
| XQLFW | +0.57 pp | -0.36 to +1.52 pp |

The paired bootstrap resamples identities with shared weights across the two policies. Both intervals span zero. The observed gain from EdgeFace review therefore remains uncertain on these test pairs.

### Results using permissively licensed model weights


| Dataset | Configuration | Accuracy | Coverage | False matches | Missed matches |
| --- | --- | --- | --- | --- | --- |
| CALFW | SFace | 87.86% | 97.70% | 15 | 75 |
| CALFW | AuraFace v1 | 88.62% | 97.70% | 16 | 67 |
| CALFW | SFace with AuraFace review | 89.06% | 97.70% | 13 | 66 |
| XQLFW | SFace | 68.19% | 78.95% | 6 | 88 |
| XQLFW | AuraFace v1 | 55.03% | 78.95% | 21 | 188 |
| XQLFW | SFace with AuraFace review | 66.02% | 78.95% | 4 | 109 |

SFace is the simpler permissive-weight XQLFW baseline in this workload. SFace with AuraFace review reduced XQLFW false matches from six to four and increased missed matches from 88 to 109. All three configurations share the same detection coverage. Candidates for the next benchmark are MIT-licensed Idiap HyperFace IR-50, Apache 2.0 Intel face-reidentification-retail-0095, and the public-domain dlib ResNet checkpoint. These are candidate releases and have no results in the local tables. [Idiap HyperFace checkpoint](https://huggingface.co/Idiap/HyperFace-50k-StyleGAN) · [Intel model manifest and license](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/face-reidentification-retail-0095/model.yml) · [dlib model release](https://github.com/davisking/dlib-models)

### XQLFW test of face detection and alignment

SFace was the verifier in all four versions. Each version chose its own cutoff on the same 760 calibration pairs, then used the same 874 held-out test pairs. The box version keeps YuNet detection and skips landmark alignment. The raw center-crop version skips both stages. The retry version keeps the original landmark path and retries no-face images at twice the resolution and a YuNet confidence threshold of 0.75. Images with multiple detected faces remain unscored.

The existing SFace landmark alignment uses the five points returned by YuNet. OpenCV computes a geometric warp to a reference template. Another detector that supplies compatible landmarks can be tested with the same alignment and encoder. That experiment would isolate detector differences.
[OpenCV face alignment implementation](https://github.com/opencv/opencv/blob/4.x/modules/objdetect/src/face_recognize.cpp)

| Preprocessing | Accuracy | Coverage | False matches | Missed matches | CPU wall p50 ms | CPU wall p95 ms |
| --- | --- | --- | --- | --- | --- | --- |
| YuNet with landmark alignment | 68.19% | 78.95% | 6 | 88 | 115.5 | 119.6 |
| YuNet with box crop only | 59.73% | 78.95% | 34 | 134 | 113.2 | 118.6 |
| Center crop without detection | 69.57% | 100.00% | 46 | 220 | 97.5 | 102.0 |
| Landmark alignment with no-face retry | 68.76% | 79.86% | 6 | 91 | 113.3 | 118.2 |

Center cropping scored all 874 pairs and produced 46 false matches. Landmark alignment produced 6. The detection retry made 8 additional decisions and 6 total false matches. That supports keeping landmark alignment for the current candidate. An Intel OpenVINO detector plus its five-point landmark regressor is a permissive replacement candidate for a separate detector comparison. [Intel detector manifest](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/face-detection-retail-0004/model.yml) · [Intel landmark manifest](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/landmarks-regression-retail-0009/model.yml)

The CPU timing sample uses the same 48 held-out pairs for each route, with two measured repeats after warm-up. Warm request processing starts with in-memory JPEG bytes and ends after scoring or abstaining. An abstention skips recognition and can shorten elapsed time. The timed sample yielded the same 80 scored requests for baseline alignment and for retry. This timing does not isolate latency for the newly recovered pairs.

[Preprocessing metrics and cutoffs](../runs/verification-audit/XQLFW_preprocessing_ablation.csv) · [CPU timing samples by route](../runs/verification-audit/XQLFW_preprocessing_timing.csv)

### Intel OpenVINO detector and landmark comparison

Both detector paths used the same SFace encoder and five-point warp. Intel's confidence threshold was selected on the calibration split from five prespecified values using balanced correctness per attempt. Its recognition cutoff used the same calibration rule as YuNet. Each CPU timing used the same 48 pairs and two repeats.

[Detector manifest](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/face-detection-retail-0004/model.yml) · [Landmark manifest](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/landmarks-regression-retail-0009/model.yml)

| Detector path | Scored / all pairs | Accuracy | False matches | Missed matches | CPU p95 ms |
| --- | --- | --- | --- | --- | --- |
| YuNet landmarks | 690/874 | 68.19% | 6 | 88 | 119.7 |
| Intel detector + landmarks | 636/874 | 64.30% | 1 | 73 | 120.9 |

[Detector comparison and selected cutoffs](../runs/verification-audit/XQLFW_detector_comparison.csv)

## 6. Runtime, resources and reproducibility


| Configuration | Parameters or initializers | Weights MiB | Load ms | First pair ms | Warm p50 ms | Warm p95 ms | CPU ms/pair | Host CPU % | Peak RSS MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SFace | 9,667,074 | 36.90 | 66.07 | 90.86 | 65.30 | 67.18 | 100.91 | 9.68 | 703.06 |
| FaceNet | 23,482,624 | 106.71 | 348.99 | 92.31 | 71.84 | 75.47 | 277.99 | 23.98 | 804.98 |
| AdaFace | 24,020,352 | 91.70 | 216.88 | 76.63 | 62.89 | 64.41 | 251.30 | 25.03 | 925.10 |
| EdgeFace | 1,770,492 | 6.84 | 4412.91 | 33.21 | 24.47 | 25.84 | 104.17 | 26.71 | 772.29 |
| AuraFace | 65,156,288 | 248.62 | 485.64 | 165.44 | 164.50 | 175.95 | 623.70 | 23.52 | 1365.01 |
| AdaFaceIR101 | 65,150,912 | 248.89 | 727.49 | 261.30 | 238.25 | 244.72 | 913.41 | 23.96 | 1088.18 |
| ArcFace | 43,590,976 | 166.31 | 234.93 | 95.10 | 94.58 | 96.98 | 370.44 | 24.63 | 1114.46 |
| YuNet | 53,112 | 0.22 | 5.71 | 12.74 | 9.77 | 10.41 | 16.93 | 10.80 | 516.91 |
| AdaFaceIR101 with FaceNet fallback route | 88,633,536 | 355.61 | 961.60 | 88.22 | 70.56 | 73.39 | 285.16 | 25.43 | 1047.35 |
| AdaFaceIR101 with EdgeFace review route | 66,921,404 | 255.73 | 5249.32 | 272.63 | 255.68 | 261.26 | 976.56 | 23.90 | 1236.92 |
| AuraFace with SFace review route | 74,823,362 | 285.52 | 481.73 | 262.43 | 220.41 | 225.08 | 785.16 | 22.24 | 1444.52 |
| ArcFace with EdgeFace review route | 45,361,468 | 173.14 | 4946.56 | 126.12 | 102.13 | 107.99 | 669.92 | 40.85 | 1254.91 |
| ArcFace with IR-101 fusion route | 108,741,888 | 415.20 | 957.49 | 336.38 | 311.13 | 320.16 | 1473.96 | 29.51 | 1413.02 |
| ArcFace with FaceNet fallback route | 67,073,600 | 273.02 | 523.80 | 86.29 | 70.41 | 73.28 | 284.51 | 25.24 | 1286.40 |


| Runtime metric | How it is measured |
| --- | --- |
| Parameters | Sum of PyTorch network parameter elements or floating-point ONNX initializer elements |
| Weight size (MiB) | Bytes on disk / 1,048,576 |
| Model load and first pair (ms) | Elapsed wall time for loading the encoder weights and, separately, processing the first pair |
| Warm p50 and p95 (ms) | Median and 95th percentile of wall times across timed pairs |
| CPU ms per pair | Mean process CPU time spent during one pair |
| Host CPU % | 100 × mean process CPU time / mean wall time / logical cores |
| Peak RSS (MiB) | Peak resident process bytes reported by Windows / 1,048,576 |
| Queue, service and response p95 | 95th percentile of arrival to lock, lock to finish, and arrival to finish |
| Burst throughput | Completed requests / burst elapsed seconds |
| HTTP latency | Client elapsed time through receipt of the response body |

### Local API latency and concurrency

The API uses YuNet and five-point alignment before AdaFace IR-101. It uses FaceNet center crops when either image fails the single-face check. The running app uses fixed cosine cutoffs 0.227061 for IR-101 and 0.388154 for FaceNet. The localhost rerun checked the route, cutoff and verdict in all 248 successful requests. The server had one worker with a shared model lock. The steady processing median measures server work after the lock. Client p95 includes upload, waiting, server processing and the response. Each row uses four bursts. One warm-up request per route precedes the recorded bursts. Each route repeats one representative pair, so these figures describe the stated workload.

![Local API concurrency](../runs/verification-audit/api-http-concurrency.png)


| Route | Concurrent requests | Measured requests | Server p50 (ms) | Client p95 (ms) | Median req/s |
| --- | --- | --- | --- | --- | --- |
| IR-101 aligned route | 1 | 4 | 396.2 | 421.7 | 2.43 |
| IR-101 aligned route | 2 | 8 | 386.3 | 777.3 | 2.58 |
| IR-101 aligned route | 4 | 16 | 380.7 | 1546.0 | 2.67 |
| IR-101 aligned route | 8 | 32 | 375.6 | 3003.8 | 2.67 |
| IR-101 aligned route | 16 | 64 | 373.8 | 5839.8 | 2.71 |
| FaceNet raw fallback | 1 | 4 | 105.0 | 113.7 | 9.25 |
| FaceNet raw fallback | 2 | 8 | 107.1 | 224.4 | 9.43 |
| FaceNet raw fallback | 4 | 16 | 103.0 | 426.9 | 9.47 |
| FaceNet raw fallback | 8 | 32 | 100.1 | 826.3 | 9.68 |
| FaceNet raw fallback | 16 | 64 | 104.0 | 1640.8 | 9.51 |

The timed CPU test uses 24 CALFW pairs per route, four PyTorch or ONNX Runtime intra-op threads and two OpenCV threads. JPEG bytes are loaded before timing. Warm pair processing includes decoding, face processing and scoring. PyTorch counts are network parameters. ONNX counts are floating-point initializer elements. Forced review rows measure the two-encoder route itself. The separate queue benchmark repeats synchronized bursts. A forced component route can differ in encoder order from its scored policy. The actual FastAPI upload benchmark produced 248 successful localhost requests across IR-101 and the FaceNet fallback. CPU profile measurements use the stated CALFW workload.

[CPU and memory measurements](../runs/verification-audit/cpu_profile.csv) · [Queueing under load](../runs/verification-audit/queue_profile.csv) · [Actual HTTP requests](../runs/verification-audit/api_http_requests.csv) · [Hardware and runtime versions](../runs/verification-audit/hardware.json)

Fresh extraction of the original six encoders reproduced all 64,230 prior scored comparisons. The audit independently checked 280 fold rows and 92 earlier held-out settings. The new fixed-cutoff table was rebuilt from saved pair scores and checked against the exported decisions and metric formulas. [Detailed audit, code checks and threshold plots](Face%20verification%20benchmark%20audit.md)

## 7. Interpreting the historical milestones

IR-101 with FaceNet fallback achieved 95.23% (5,714 of 6,000 pairs) in the original published CALFW fold experiment. That experiment recalibrated thresholds for each fold. The main comparison above uses one set of settings per dataset and holds out identities. Use the historical score when discussing the earlier published-fold benchmark.

The distributed app JSON contains two fixed cutoffs calibrated using the full CALFW pair list. The 95.23% historical score came from fold-specific cutoffs. The HTTP benchmark checks request handling and timing for both routes. It does not constitute a fresh accuracy test of the packaged app.
[Offline replay of the shipped cutoffs on saved CALFW and XQLFW scores](../runs/verification-audit/fixed_app_cutoff_replay.csv)

### Supplemental cross-dataset stress test

The transfer-only experiment chose settings on CALFW and applied them unchanged to 6,000 XQLFW pairs. Its identity-filtered subset contained 481 genuine and 561 impostor pairs. This measures cutoff transfer to a different benchmark. The main tables above report same-dataset calibration.

[Cross-dataset results](../runs/verification-audit/fixed_CALFW_to_XQLFW.csv) · [Cross-dataset coverage plot](../runs/verification-audit/fixed-transfer-coverage.png)

These are controlled pair-list experiments. A real-world evaluation would need an independently collected, representative sample with a fixed release configuration and separate measures for face acquisition, liveness, latency and user retries. At low false-match targets, report the exact impostor count and observed errors. A measured zero can still reflect a small test sample.

## 8. What drove the remaining errors

On XQLFW, the original IR-101 cascade made 84 errors. It missed 48 genuine matches and accepted 5 impostors on aligned pairs. On raw fallback pairs, it missed 18 genuine matches and accepted 13 impostors. Better detection and alignment would reduce reliance on raw crops. Quality-focused encoder training would address the larger group of missed genuine matches on aligned pairs. These are concrete follow-up experiments. The held-out results above evaluate fitted embedding heads with frozen encoders.

### Additional detector and verifier experiments

The Octuplet Loss paper reports 95.12% accuracy on the standard 6,000-pair XQLFW protocol with ten-fold cross-validation. We measured its released FaceTransformer checkpoint with the local fixed-cutoff protocol. FaceMesh provides the first five-point alignment, with YuNet and Intel as backup landmark sources. The center retry runs only on images the original chain could not align. The complete route also scores raw center crops. Separate aligned and raw cutoffs are chosen on calibration pairs for each route. If the raw route lacks either class in calibration, use the aligned cutoff. Score ensembles use logistic regression on fit identities, then choose a single cutoff on calibration identities. The same held-out pairs are reused for these exploratory comparisons. The checkpoint release lists MS1M for pretraining and fine-tuning. The downloaded ONNX file matched the publisher manifest's SHA-256. Training identity overlap remains unverified. [Octuplet Loss paper](https://arxiv.org/abs/2207.06726) · [MIT-tagged checkpoint and training provenance](https://huggingface.co/Martlgap/FaceTransformerOctupletLoss)

| Dataset | Configuration | Correct / all pairs | Accuracy | Coverage | False matches | Missed matches |
| --- | --- | --- | --- | --- | --- | --- |
| CALFW | Original score ensemble | 854/914 | 93.44% | 100.00% | 0 | 60 |
| XQLFW | Original score ensemble | 819/874 | 93.71% | 100.00% | 12 | 43 |
| XQLFW | FaceTransformer, FaceMesh only | 627/874 | 71.74% | 74.37% | 3 | 20 |
| XQLFW | FaceTransformer, landmark alignment required | 735/874 | 84.10% | 87.64% | 4 | 27 |
| XQLFW | FaceTransformer, raw fallback with shared cutoff | 792/874 | 90.62% | 100.00% | 4 | 78 |
| XQLFW | FaceTransformer, raw fallback with separate cutoffs | 829/874 | 94.85% | 100.00% | 11 | 34 |
| XQLFW | FaceTransformer + center retry, FaceMesh only | 682/874 | 78.03% | 80.66% | 3 | 20 |
| XQLFW | FaceTransformer + center retry, landmark alignment required | 802/874 | 91.76% | 95.88% | 4 | 32 |
| XQLFW | FaceTransformer + center retry, raw fallback with shared cutoff | 818/874 | 93.59% | 100.00% | 4 | 52 |
| XQLFW | FaceTransformer + center retry, raw fallback with separate cutoffs | 836/874 | 95.65% | 100.00% | 6 | 32 |
| CALFW | FaceTransformer, FaceMesh only | 825/914 | 90.26% | 97.81% | 8 | 61 |
| CALFW | FaceTransformer, landmark alignment required | 833/914 | 91.14% | 98.80% | 9 | 61 |
| CALFW | FaceTransformer, raw fallback with shared cutoff | 838/914 | 91.68% | 100.00% | 9 | 67 |
| CALFW | FaceTransformer, raw fallback with separate cutoffs | 840/914 | 91.90% | 100.00% | 10 | 64 |
| CALFW | FaceTransformer + center retry, FaceMesh only | 830/914 | 90.81% | 98.36% | 8 | 61 |
| CALFW | FaceTransformer + center retry, landmark alignment required | 838/914 | 91.68% | 99.34% | 9 | 61 |
| CALFW | FaceTransformer + center retry, raw fallback using aligned cutoff | 842/914 | 92.12% | 100.00% | 9 | 63 |

### Why 68.19%, 90.39% and 95.65% can all be correct

YuNet supplied landmarks for 690 of the 874 XQLFW pairs. SFace verified 596 pairs correctly and abstained on 184 attempts. Using the same YuNet detections, IR-101 and EdgeFace review got 637 aligned pairs right. FaceNet recovered another 153 correct decisions on the raw route. That produced 790 correct decisions across the same test set. The newer FaceTransformer experiment changes both alignment and the verifier, so the overall gain measures the combined change.

The FaceTransformer path tries FaceMesh, YuNet and Intel landmarks. A failed alignment triggers a retry on the central 80% of the image enlarged 2×, with the YuNet confidence cutoff lowered to 0.65. An image still missing landmarks uses its center crop. The raw cutoff applies when either image used the center crop. The confidence gate and both verification cutoffs are fixed for held-out testing.

| FaceTransformer route | Pairs | Correct | False matches | Missed matches |
| --- | --- | --- | --- | --- |
| aligned | 838 | 802 | 4 | 32 |
| raw fallback | 36 | 34 | 2 | 0 |
| total | 874 | 836 | 6 | 32 |

The raw route accepted 2 of 6 impostor test pairs. This route has a small denominator and warrants its own validation. The aligned cutoff used 737 calibration pairs. The raw cutoff used 23, of which 2 were impostor pairs. The observed full-coverage accuracy clears the study target, with limited evidence for the raw cutoff on novel impostors.

The paired accuracy gain against the original three-stage cascade was +5.26 percentage points. The approximate paired identity-bootstrap interval was +2.79 to +8.02 points. These estimates reflect the same previously examined XQLFW test cohort.

![FaceTransformer scores and frozen cutoffs](../runs/verification-audit/XQLFW_face_transformer_scores.png)

[Independent FaceTransformer replay](../runs/verification-audit/XQLFW_face_transformer_verified.csv)

### Why the cutoff moved from 0.227 to 0.779

The packaged app cutoff of 0.227 applies to AdaFace IR-101 and was calibrated using the CALFW pair list. FaceTransformer uses a different embedding and preprocessing chain. On the same 690 XQLFW test pairs that both aligned pipelines scored, the median impostor score was −0.004 for IR-101 and 0.719 for FaceTransformer. The corresponding genuine medians were 0.393 and 0.869. The score ranges shifted upward for both classes. The same numeric cutoff therefore gives very different decisions.

For illustration, applying the app's 0.227 cutoff to FaceTransformer would accept all 173 impostor pairs on its aligned XQLFW route. The calibrated 0.779 cutoff accepted four. The raw route uses its own 0.698 cutoff. Cosine similarity is a comparison between vectors on a −1 to 1 scale. It carries no direct probability interpretation.

### FaceTransformer CPU timing

Median wall time was 162.1 ms and p95 was 216.7 ms on 96 sequential requests. The harness used 48 held-out XQLFW pairs, two repeats and four warm-up requests. Timing includes JPEG decoding, detection and retry when needed, embeddings and scoring. JPEG bytes were already in memory. The requests reproduced cached routes and decisions with a maximum cosine change of 0.000000. An independent live rerun matched the same cached outputs and measured 176.1 ms median and 219.0 ms p95. The measured FaceTransformer path is a local research runner. The HTTP concurrency table applies to the packaged IR-101 and FaceNet API.

[FaceTransformer timing and replay](../runs/verification-audit/XQLFW_face_transformer_timing.csv)

## 9. Independent code and results review

A separate reviewer started with the workspace files and replayed confusion counts, inspected preprocessing and exercised the CPU scoring routes. The review found that the command-line wrapper rejected the packaged calibration JSON and that one cascade statistic combined EdgeFace review with raw FaceNet fallback. The command now accepts and validates the packaged JSON. The tables count the two routes independently.

The package documentation labels the historical fold result and the shipped fixed cutoffs explicitly. The benchmark exports record calibration scores and decisions for each configuration with a continuous score, so a second implementation can recover the selected cutoff and verify the resulting metrics. Archive verification checks CRC and confirms that the Windows app ZIP contains the updated source.

### What reproduces and what still limits the conclusions


| Review question | Finding and consequence |
| --- | --- |
| Do the reported decisions add up? | Two reviewers replayed cutoffs, labels, routes and confusion counts from pair-level files. The headline results reproduced. The checks establish numerical reproducibility of these runs. |
| Why did the test size shrink? | One identity hash assigns roughly 55% of people to fitting, 20% to calibration, and 25% to testing. Both endpoints must be in the same split. CALFW retained 742 genuine and 172 impostor test pairs. XQLFW retained 695 and 179. The genuine-heavy mix makes raw accuracy more sensitive to missed matches. Inspect FMR and FNMR alongside it. |
| Did test labels set the cutoffs? | The replay recovered the cutoffs from calibration pairs with disjoint local identities. Earlier experiments used these test cohorts, so the comparisons remain exploratory. Checkpoint training-identity overlap remains unresolved. |
| Can we attribute the gain to one model? | The final FaceTransformer pipeline changed the verifier, detector chain, retry and raw route. The preprocessing and Intel/SFace tests isolate narrower differences. The aggregate FaceTransformer gain measures the combined pipeline change. |
| Can we rely on fallback FMR? | XQLFW raw calibration included two impostor pairs. The XQLFW raw route accepted two of six test impostors. CALFW had zero raw calibration pairs and reused its aligned cutoff. Each condition needs a larger independent raw-route sample. |
| Does the benchmark describe deployed accuracy and speed? | Historical CALFW pair folds recalibrated thresholds across folds. The shipped API uses fixed IR-101 and FaceNet cutoffs, and localhost bursts used one fixture per route. FaceTransformer timing covers warm sequential requests. Representative release accuracy, user retries, mixed load and liveness require separate measurements. |
| Which checkpoints can be distributed? | Model source, checkpoint license and training-data provenance are separate. The tested commercial-use constraints are recorded per checkpoint. The FaceTransformer download matched its publisher hash. The report records the release's MIT tag and its MS1M provenance. |

## Results and review evidence


| Evidence | Contents |
| --- | --- |
| [Verification metrics](../runs/verification-audit/metrics.csv) | All models and both operating points |
| [Published fold rows](../runs/verification-audit/fold_metrics.csv) | Per-fold cutoffs and decisions summarized as metrics |
| [Dataset splits](../runs/verification-audit/partitions.csv) | Genuine and impostor counts for every partition |
| [Preprocessing comparison](../runs/verification-audit/XQLFW_preprocessing_ablation.csv) | YuNet alignment, box crop, raw crop and retry |
| [Detector comparison](../runs/verification-audit/XQLFW_detector_comparison.csv) | YuNet and Intel using SFace |
| [Original score ensemble](../runs/verification-audit/score_ensemble.csv) | Both datasets with fixed calibration |
| [CALFW FaceTransformer](../runs/verification-audit/CALFW_face_transformer_center_retry.csv) | Route metrics and cutoffs |
| [XQLFW FaceTransformer](../runs/verification-audit/XQLFW_face_transformer_center_retry.csv) | Route metrics and cutoffs |
| [Independent CALFW replay](../runs/verification-audit/CALFW_face_transformer_verified.csv) | Pair counts and route confusion counts |
| [Independent XQLFW replay](../runs/verification-audit/XQLFW_face_transformer_verified.csv) | Pair counts and route confusion counts |
| [Integrity checks](../runs/verification-audit/integrity_audit.json) | Dataset verification and source/evidence hashes |
| [Checkpoint manifest](../runs/verification-audit/model_manifest.csv) | Weights, file sizes and SHA-256 values |

## Run the benchmark

Open PowerShell in the project root and run the following command. The default verifies the prepared workspace and regenerates this report. It checks checkpoint hashes and recomputes aggregate results from saved evidence.

```powershell
& '.\Run Benchmark.cmd'
```

The runner also accepts scores, face-transformer and latency. See the root README for prerequisites, what each mode rebuilds and where outputs are written.

[Benchmark setup and commands](../README.md)
