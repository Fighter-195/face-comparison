# Face verification benchmark

The study measures one-to-one verification of labeled image pairs. CALFW stresses age differences and XQLFW stresses quality differences. Both protocols contain 3,000 genuine and 3,000 impostor comparisons. [CALFW paper](https://arxiv.org/abs/1708.08197) · [XQLFW paper](https://arxiv.org/abs/2108.10290)

## Results against the 95% target

**CALFW.** AdaFaceIR101 + EdgeFace review + FaceNet fallback (cascade) led with 93.65% correct per attempt, 93.65% on scored pairs and 100.00% coverage. It missed the 95% per-attempt target across 914 test pairs. FMR was 2.91% and FNMR was 7.14%. This is a retrospective comparison of the evaluated configurations.

**XQLFW.** AdaFaceIR101 + EdgeFace review + FaceNet fallback (cascade) led with 90.39% correct per attempt, 90.39% on scored pairs and 100.00% coverage. It missed the 95% per-attempt target across 874 test pairs. FMR was 10.06% and FNMR was 9.50%. This is a retrospective comparison of the evaluated configurations.

| Dataset | ArcFace accuracy on scored pairs | Coverage | Correct per attempt | FMR |
| --- | --- | --- | --- | --- |
| CALFW | 93.62% | 97.70% | 91.47% | 3.57% |
| XQLFW | 94.93% | 78.95% | 74.94% | 2.10% |

On XQLFW, EdgeFace-to-ArcFace review scored 96.52% of the scored pairs correctly, with 78.95% coverage. ArcFace ran on 84 test pairs. The EdgeFace-to-IR-101 review with raw fallback reached 89.02% correct per attempt at 2.79% FMR and 100.00% coverage.

On XQLFW, the stricter cutoff for the three-stage cascade changed FMR from 10.06% to 2.23% and FNMR from 9.50% to 19.28%. EdgeFace had the lowest warm CPU p95 among the standalone encoders at 25.8 ms.

## Method

YuNet detects faces at confidence 0.85. Exactly one detection per image is required for the single-encoder path. SFace landmarks align each face, and each encoder uses its own input normalization. Unit-normalized embeddings are compared by cosine similarity. The fallback scores square center crops of both originals with FaceNet. The EdgeFace review uses a fixed ±0.02 band and AuraFace uses SFace review within ±0.03.

Published-fold results fit cutoffs on nine pair folds and apply them to the remaining fold. These pair folds can share identities. The original pretraining datasets were not audited for overlap with test identities. For the identity-disjoint study a deterministic identity hash partitions each dataset into approximately 55% fit, 20% calibration and 25% test by identity. Pairs crossing partitions are excluded. The frozen and fitted versions use identical test pairs. Each fitted head learns one scale per embedding dimension with regularized binary cross-entropy and 60 Adam steps. Encoder weights remain frozen.

The balanced cutoff maximizes calibration recall minus FMR. The stricter cutoff maximizes recall subject to at most 1% empirical calibration FMR for the relevant stage in legacy cascades. New globally calibrated policies normalize each model on fit impostors, either review near a fit-only gate or fuse scores, and choose a single cutoff for the routed score distribution on calibration pairs. The current benchmark test identities have been evaluated before, so new policies are exploratory and need an independent confirmatory benchmark. Observed test FMR is reported and can exceed 1%, especially for cascades and small routed subsets. Identity partitioning removes cross-partition impostor pairs, so the test sets are approximately 80% genuine. An always-match baseline thus scores around 80% accuracy while accepting every impostor. Read correct per attempt together with class-specific error rates and balanced accuracy. One error changes the measured rate by 100 divided by the number of scored trials in that class, in percentage points. Pairs can repeat identities, so pair counts overstate the number of independent observations. Raw transfer measures score-threshold portability between overlapping datasets.

### Protocol audit

| Dataset | Images | Identities | Shared identities | Pairs free of shared identities |
| --- | --- | --- | --- | --- |
| CALFW | 7156 | 2996 | 2207 | 883 |
| XQLFW | 7263 | 3743 | 2207 | 1042 |


| Dataset | Split | Genuine | Impostor |
| --- | --- | --- | --- |
| CALFW | fit | 1645 | 954 |
| CALFW | calibration | 613 | 111 |
| CALFW | test | 742 | 172 |
| CALFW | cross_partition_excluded | 0 | 1763 |
| XQLFW | fit | 1672 | 933 |
| XQLFW | calibration | 633 | 127 |
| XQLFW | test | 695 | 179 |
| XQLFW | cross_partition_excluded | 0 | 1761 |

## CALFW

YuNet found one face in 7,077 of 7,156 referenced images. It found zero in 8 and multiple faces in 71. Unreadable images totaled 0.

### Published pair folds, balanced cutoff

| Model | Variant | Scored | Accuracy | Correct/attempt | Precision | Recall | F1 | FMR | FNMR | TP/TN/FP/FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SFace | frozen | 5872/6000 | 92.20% | 90.23% | 95.85% | 88.22% | 91.88% | 3.81% | 11.78% | 2590/2824/112/346 |
| FaceNet | frozen | 5872/6000 | 86.72% | 84.87% | 90.04% | 82.56% | 86.14% | 9.13% | 17.44% | 2424/2668/268/512 |
| AdaFace | frozen | 5872/6000 | 93.00% | 91.02% | 96.60% | 89.13% | 92.72% | 3.13% | 10.87% | 2617/2844/92/319 |
| EdgeFace | frozen | 5872/6000 | 93.94% | 91.93% | 97.39% | 90.29% | 93.71% | 2.42% | 9.71% | 2651/2865/71/285 |
| AuraFace | frozen | 5872/6000 | 92.08% | 90.12% | 95.54% | 88.28% | 91.77% | 4.12% | 11.72% | 2592/2815/121/344 |
| AdaFaceIR101 | frozen | 5872/6000 | 95.62% | 93.58% | 99.01% | 92.17% | 95.47% | 0.92% | 7.83% | 2706/2909/27/230 |
| ArcFace | frozen | 5872/6000 | 95.81% | 93.77% | 99.52% | 92.06% | 95.65% | 0.44% | 7.94% | 2703/2923/13/233 |

### Identity-disjoint test, balanced cutoff

| Model | Variant | Scored | Accuracy | Correct/attempt | Precision | Recall | F1 | FMR | FNMR | TP/TN/FP/FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SFace | frozen | 893/914 | 89.92% | 87.86% | 97.74% | 89.66% | 93.53% | 8.93% | 10.34% | 650/153/15/75 |
| SFace | trained embedding head | 893/914 | 90.03% | 87.96% | 98.04% | 89.52% | 93.58% | 7.74% | 10.48% | 649/155/13/76 |
| FaceNet | frozen | 893/914 | 80.52% | 78.67% | 97.42% | 78.07% | 86.68% | 8.93% | 21.93% | 566/153/15/159 |
| FaceNet | trained embedding head | 893/914 | 84.43% | 82.49% | 96.96% | 83.45% | 89.70% | 11.31% | 16.55% | 605/149/19/120 |
| AdaFace | frozen | 893/914 | 90.03% | 87.96% | 99.23% | 88.41% | 93.51% | 2.98% | 11.59% | 641/163/5/84 |
| AdaFace | trained embedding head | 893/914 | 91.94% | 89.82% | 98.37% | 91.59% | 94.86% | 6.55% | 8.41% | 664/157/11/61 |
| EdgeFace | frozen | 893/914 | 91.27% | 89.17% | 98.94% | 90.21% | 94.37% | 4.17% | 9.79% | 654/161/7/71 |
| EdgeFace | trained embedding head | 893/914 | 90.82% | 88.73% | 98.79% | 89.79% | 94.08% | 4.76% | 10.21% | 651/160/8/74 |
| AuraFace | frozen | 893/914 | 90.71% | 88.62% | 97.63% | 90.76% | 94.07% | 9.52% | 9.24% | 658/152/16/67 |
| AuraFace | trained embedding head | 893/914 | 87.35% | 85.34% | 97.81% | 86.34% | 91.72% | 8.33% | 13.66% | 626/154/14/99 |
| AdaFaceIR101 | frozen | 893/914 | 93.84% | 91.68% | 99.85% | 92.55% | 96.06% | 0.60% | 7.45% | 671/167/1/54 |
| AdaFaceIR101 | trained embedding head | 893/914 | 93.39% | 91.25% | 100.00% | 91.86% | 95.76% | 0.00% | 8.14% | 666/168/0/59 |
| ArcFace | frozen | 893/914 | 93.62% | 91.47% | 99.12% | 92.97% | 95.94% | 3.57% | 7.03% | 674/162/6/51 |
| ArcFace | trained embedding head | 893/914 | 93.51% | 91.36% | 99.55% | 92.41% | 95.85% | 1.79% | 7.59% | 670/165/3/55 |
| AdaFaceIR101 + FaceNet fallback | cascade | 914/914 | 93.44% | 93.44% | 99.42% | 92.45% | 95.81% | 2.33% | 7.55% | 686/168/4/56 |
| AdaFaceIR101 + EdgeFace review + FaceNet fallback | cascade | 914/914 | 93.65% | 93.65% | 99.28% | 92.86% | 95.96% | 2.91% | 7.14% | 689/167/5/53 |
| AuraFace + SFace review | cascade | 893/914 | 90.93% | 88.84% | 97.35% | 91.31% | 94.23% | 10.71% | 8.69% | 662/150/18/63 |
| EdgeFace fast path + IR-101 review | global calibration | 893/914 | 93.39% | 91.25% | 99.26% | 92.55% | 95.79% | 2.98% | 7.45% | 671/163/5/54 |
| EdgeFace fast path + ArcFace review | global calibration | 893/914 | 92.95% | 90.81% | 98.82% | 92.41% | 95.51% | 4.76% | 7.59% | 670/160/8/55 |
| ArcFace + IR-101 fusion | global calibration | 893/914 | 93.95% | 91.79% | 99.56% | 92.97% | 96.15% | 1.79% | 7.03% | 674/165/3/51 |
| ArcFace + raw FaceNet fallback | global calibration | 914/914 | 92.45% | 92.45% | 99.12% | 91.51% | 95.16% | 3.49% | 8.49% | 679/166/6/63 |
| EdgeFace + IR-101 review + raw fallback | global calibration | 914/914 | 92.56% | 92.56% | 99.27% | 91.51% | 95.23% | 2.91% | 8.49% | 679/167/5/63 |
| SFace fast path + AuraFace review | global calibration | 893/914 | 91.15% | 89.06% | 98.07% | 90.90% | 94.35% | 7.74% | 9.10% | 659/155/13/66 |

### Identity-disjoint test, 1% calibration FMR target

| Model | Variant | Scored | Accuracy | Correct/attempt | Precision | Recall | F1 | FMR | FNMR | TP/TN/FP/FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SFace | frozen | 893/914 | 89.92% | 87.86% | 97.74% | 89.66% | 93.53% | 8.93% | 10.34% | 650/153/15/75 |
| SFace | trained embedding head | 893/914 | 90.03% | 87.96% | 98.04% | 89.52% | 93.58% | 7.74% | 10.48% | 649/155/13/76 |
| FaceNet | frozen | 893/914 | 71.89% | 70.24% | 98.57% | 66.34% | 79.31% | 4.17% | 33.66% | 481/161/7/244 |
| FaceNet | trained embedding head | 893/914 | 70.77% | 69.15% | 99.36% | 64.41% | 78.16% | 1.79% | 35.59% | 467/165/3/258 |
| AdaFace | frozen | 893/914 | 90.03% | 87.96% | 99.23% | 88.41% | 93.51% | 2.98% | 11.59% | 641/163/5/84 |
| AdaFace | trained embedding head | 893/914 | 85.78% | 83.81% | 100.00% | 82.48% | 90.40% | 0.00% | 17.52% | 598/168/0/127 |
| EdgeFace | frozen | 893/914 | 91.27% | 89.17% | 98.94% | 90.21% | 94.37% | 4.17% | 9.79% | 654/161/7/71 |
| EdgeFace | trained embedding head | 893/914 | 90.03% | 87.96% | 99.23% | 88.41% | 93.51% | 2.98% | 11.59% | 641/163/5/84 |
| AuraFace | frozen | 893/914 | 78.28% | 76.48% | 99.81% | 73.38% | 84.58% | 0.60% | 26.62% | 532/167/1/193 |
| AuraFace | trained embedding head | 893/914 | 70.77% | 69.15% | 99.36% | 64.41% | 78.16% | 1.79% | 35.59% | 467/165/3/258 |
| AdaFaceIR101 | frozen | 893/914 | 94.06% | 91.90% | 99.85% | 92.83% | 96.21% | 0.60% | 7.17% | 673/167/1/52 |
| AdaFaceIR101 | trained embedding head | 893/914 | 93.73% | 91.58% | 99.85% | 92.41% | 95.99% | 0.60% | 7.59% | 670/167/1/55 |
| ArcFace | frozen | 893/914 | 93.62% | 91.47% | 99.12% | 92.97% | 95.94% | 3.57% | 7.03% | 674/162/6/51 |
| ArcFace | trained embedding head | 893/914 | 93.62% | 91.47% | 99.12% | 92.97% | 95.94% | 3.57% | 7.03% | 674/162/6/51 |
| AdaFaceIR101 + FaceNet fallback | cascade | 914/914 | 92.89% | 92.89% | 99.85% | 91.37% | 95.43% | 0.58% | 8.63% | 678/171/1/64 |
| AdaFaceIR101 + EdgeFace review + FaceNet fallback | cascade | 914/914 | 92.23% | 92.23% | 99.85% | 90.57% | 94.98% | 0.58% | 9.43% | 672/171/1/70 |
| AuraFace + SFace review | cascade | 893/914 | 81.52% | 79.65% | 99.47% | 77.66% | 87.22% | 1.79% | 22.34% | 563/165/3/162 |
| EdgeFace fast path + IR-101 review | global calibration | 893/914 | 93.39% | 91.25% | 99.26% | 92.55% | 95.79% | 2.98% | 7.45% | 671/163/5/54 |
| EdgeFace fast path + ArcFace review | global calibration | 893/914 | 92.95% | 90.81% | 98.82% | 92.41% | 95.51% | 4.76% | 7.59% | 670/160/8/55 |
| ArcFace + IR-101 fusion | global calibration | 893/914 | 93.95% | 91.79% | 99.56% | 92.97% | 96.15% | 1.79% | 7.03% | 674/165/3/51 |
| ArcFace + raw FaceNet fallback | global calibration | 914/914 | 92.45% | 92.45% | 99.12% | 91.51% | 95.16% | 3.49% | 8.49% | 679/166/6/63 |
| EdgeFace + IR-101 review + raw fallback | global calibration | 914/914 | 92.56% | 92.56% | 99.27% | 91.51% | 95.23% | 2.91% | 8.49% | 679/167/5/63 |
| SFace fast path + AuraFace review | global calibration | 893/914 | 90.26% | 88.18% | 98.78% | 89.10% | 93.69% | 4.76% | 10.90% | 646/160/8/79 |

![CALFW cosine scores](../runs/verification-audit/CALFW-similarities.png)

![CALFW threshold sweep](../runs/verification-audit/CALFW-threshold-sweep.png)

![CALFW operating curves](../runs/verification-audit/CALFW-operating-curves.png)

## XQLFW

YuNet found one face in 6,520 of 7,263 referenced images. It found zero in 127 and multiple faces in 616. Unreadable images totaled 0.

### Published pair folds, balanced cutoff

| Model | Variant | Scored | Accuracy | Correct/attempt | Precision | Recall | F1 | FMR | FNMR | TP/TN/FP/FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SFace | frozen | 4833/6000 | 89.51% | 72.10% | 92.50% | 85.72% | 88.98% | 6.79% | 14.28% | 2047/2279/166/341 |
| FaceNet | frozen | 4833/6000 | 82.52% | 66.47% | 85.54% | 77.76% | 81.47% | 12.84% | 22.24% | 1857/2131/314/531 |
| AdaFace | frozen | 4833/6000 | 87.83% | 70.75% | 89.58% | 85.30% | 87.39% | 9.69% | 14.70% | 2037/2208/237/351 |
| EdgeFace | frozen | 4833/6000 | 92.99% | 74.90% | 96.93% | 88.61% | 92.58% | 2.74% | 11.39% | 2116/2378/67/272 |
| AuraFace | frozen | 4833/6000 | 73.97% | 59.58% | 78.89% | 64.61% | 71.04% | 16.89% | 35.39% | 1543/2032/413/845 |
| AdaFaceIR101 | frozen | 4833/6000 | 93.23% | 75.10% | 95.42% | 90.66% | 92.98% | 4.25% | 9.34% | 2165/2341/104/223 |
| ArcFace | frozen | 4833/6000 | 96.21% | 77.50% | 97.50% | 94.77% | 96.11% | 2.37% | 5.23% | 2263/2387/58/125 |

### Identity-disjoint test, balanced cutoff

| Model | Variant | Scored | Accuracy | Correct/attempt | Precision | Recall | F1 | FMR | FNMR | TP/TN/FP/FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SFace | frozen | 690/874 | 86.38% | 68.19% | 98.71% | 83.91% | 90.71% | 4.20% | 16.09% | 459/137/6/88 |
| SFace | trained embedding head | 690/874 | 86.81% | 68.54% | 98.72% | 84.46% | 91.03% | 4.20% | 15.54% | 462/137/6/85 |
| FaceNet | frozen | 690/874 | 79.13% | 62.47% | 95.90% | 76.97% | 85.40% | 12.59% | 23.03% | 421/125/18/126 |
| FaceNet | trained embedding head | 690/874 | 83.77% | 66.13% | 94.48% | 84.46% | 89.19% | 18.88% | 15.54% | 462/116/27/85 |
| AdaFace | frozen | 690/874 | 88.99% | 70.25% | 96.27% | 89.58% | 92.80% | 13.29% | 10.42% | 490/124/19/57 |
| AdaFace | trained embedding head | 690/874 | 84.93% | 67.05% | 94.93% | 85.56% | 90.00% | 17.48% | 14.44% | 468/118/25/79 |
| EdgeFace | frozen | 690/874 | 92.03% | 72.65% | 98.05% | 91.77% | 94.81% | 6.99% | 8.23% | 502/133/10/45 |
| EdgeFace | trained embedding head | 690/874 | 92.75% | 73.23% | 97.70% | 93.05% | 95.32% | 8.39% | 6.95% | 509/131/12/38 |
| AuraFace | frozen | 690/874 | 69.71% | 55.03% | 94.47% | 65.63% | 77.45% | 14.69% | 34.37% | 359/122/21/188 |
| AuraFace | trained embedding head | 690/874 | 65.65% | 51.83% | 92.12% | 61.97% | 74.10% | 20.28% | 38.03% | 339/114/29/208 |
| AdaFaceIR101 | frozen | 690/874 | 91.59% | 72.31% | 99.00% | 90.31% | 94.46% | 3.50% | 9.69% | 494/138/5/53 |
| AdaFaceIR101 | trained embedding head | 690/874 | 90.72% | 71.62% | 98.59% | 89.58% | 93.87% | 4.90% | 10.42% | 490/136/7/57 |
| ArcFace | frozen | 690/874 | 94.93% | 74.94% | 99.42% | 94.15% | 96.71% | 2.10% | 5.85% | 515/140/3/32 |
| ArcFace | trained embedding head | 690/874 | 93.77% | 74.03% | 98.65% | 93.42% | 95.96% | 4.90% | 6.58% | 511/136/7/36 |
| AdaFaceIR101 + FaceNet fallback | cascade | 874/874 | 89.82% | 89.82% | 97.20% | 89.78% | 93.34% | 10.06% | 10.22% | 624/161/18/71 |
| AdaFaceIR101 + EdgeFace review + FaceNet fallback | cascade | 874/874 | 90.39% | 90.39% | 97.22% | 90.50% | 93.74% | 10.06% | 9.50% | 629/161/18/66 |
| AuraFace + SFace review | cascade | 690/874 | 75.80% | 59.84% | 94.39% | 73.86% | 82.87% | 16.78% | 26.14% | 404/119/24/143 |
| EdgeFace fast path + IR-101 review | global calibration | 690/874 | 93.19% | 73.57% | 99.41% | 91.96% | 95.54% | 2.10% | 8.04% | 503/140/3/44 |
| EdgeFace fast path + ArcFace review | global calibration | 690/874 | 96.52% | 76.20% | 98.88% | 96.71% | 97.78% | 4.20% | 3.29% | 529/137/6/18 |
| ArcFace + IR-101 fusion | global calibration | 690/874 | 94.93% | 74.94% | 99.04% | 94.52% | 96.73% | 3.50% | 5.48% | 517/138/5/30 |
| ArcFace + raw FaceNet fallback | global calibration | 874/874 | 87.99% | 87.99% | 99.33% | 85.47% | 91.88% | 2.23% | 14.53% | 594/175/4/101 |
| EdgeFace + IR-101 review + raw fallback | global calibration | 874/874 | 89.02% | 89.02% | 99.18% | 86.91% | 92.64% | 2.79% | 13.09% | 604/174/5/91 |
| SFace fast path + AuraFace review | global calibration | 690/874 | 83.62% | 66.02% | 99.10% | 80.07% | 88.57% | 2.80% | 19.93% | 438/139/4/109 |

### Identity-disjoint test, 1% calibration FMR target

| Model | Variant | Scored | Accuracy | Correct/attempt | Precision | Recall | F1 | FMR | FNMR | TP/TN/FP/FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SFace | frozen | 690/874 | 86.38% | 68.19% | 98.71% | 83.91% | 90.71% | 4.20% | 16.09% | 459/137/6/88 |
| SFace | trained embedding head | 690/874 | 81.30% | 64.19% | 99.29% | 76.97% | 86.71% | 2.10% | 23.03% | 421/140/3/126 |
| FaceNet | frozen | 690/874 | 58.26% | 46.00% | 97.79% | 48.45% | 64.79% | 4.20% | 51.55% | 265/137/6/282 |
| FaceNet | trained embedding head | 690/874 | 61.88% | 48.86% | 97.97% | 53.02% | 68.80% | 4.20% | 46.98% | 290/137/6/257 |
| AdaFace | frozen | 690/874 | 78.70% | 62.13% | 98.78% | 74.04% | 84.64% | 3.50% | 25.96% | 405/138/5/142 |
| AdaFace | trained embedding head | 690/874 | 66.81% | 52.75% | 99.69% | 58.32% | 73.59% | 0.70% | 41.68% | 319/142/1/228 |
| EdgeFace | frozen | 690/874 | 91.74% | 72.43% | 99.00% | 90.49% | 94.56% | 3.50% | 9.51% | 495/138/5/52 |
| EdgeFace | trained embedding head | 690/874 | 89.71% | 70.82% | 98.97% | 87.93% | 93.13% | 3.50% | 12.07% | 481/138/5/66 |
| AuraFace | frozen | 690/874 | 56.52% | 44.62% | 98.05% | 46.07% | 62.69% | 3.50% | 53.93% | 252/138/5/295 |
| AuraFace | trained embedding head | 690/874 | 45.94% | 36.27% | 97.28% | 32.72% | 48.97% | 3.50% | 67.28% | 179/138/5/368 |
| AdaFaceIR101 | frozen | 690/874 | 89.57% | 70.71% | 99.17% | 87.57% | 93.01% | 2.80% | 12.43% | 479/139/4/68 |
| AdaFaceIR101 | trained embedding head | 690/874 | 79.57% | 62.81% | 99.75% | 74.41% | 85.24% | 0.70% | 25.59% | 407/142/1/140 |
| ArcFace | frozen | 690/874 | 95.22% | 75.17% | 99.42% | 94.52% | 96.91% | 2.10% | 5.48% | 517/140/3/30 |
| ArcFace | trained embedding head | 690/874 | 89.71% | 70.82% | 100.00% | 87.02% | 93.06% | 0.00% | 12.98% | 476/143/0/71 |
| AdaFaceIR101 + FaceNet fallback | cascade | 874/874 | 83.98% | 83.98% | 99.12% | 80.58% | 88.89% | 2.79% | 19.42% | 560/174/5/135 |
| AdaFaceIR101 + EdgeFace review + FaceNet fallback | cascade | 874/874 | 84.21% | 84.21% | 99.29% | 80.72% | 89.05% | 2.23% | 19.28% | 561/175/4/134 |
| AuraFace + SFace review | cascade | 690/874 | 60.72% | 47.94% | 98.59% | 51.19% | 67.39% | 2.80% | 48.81% | 280/139/4/267 |
| EdgeFace fast path + IR-101 review | global calibration | 690/874 | 93.19% | 73.57% | 99.41% | 91.96% | 95.54% | 2.10% | 8.04% | 503/140/3/44 |
| EdgeFace fast path + ArcFace review | global calibration | 690/874 | 94.35% | 74.49% | 99.42% | 93.42% | 96.32% | 2.10% | 6.58% | 511/140/3/36 |
| ArcFace + IR-101 fusion | global calibration | 690/874 | 93.91% | 74.14% | 99.41% | 92.87% | 96.03% | 2.10% | 7.13% | 508/140/3/39 |
| ArcFace + raw FaceNet fallback | global calibration | 874/874 | 88.44% | 88.44% | 99.34% | 86.04% | 92.21% | 2.23% | 13.96% | 598/175/4/97 |
| EdgeFace + IR-101 review + raw fallback | global calibration | 874/874 | 85.35% | 85.35% | 99.48% | 82.01% | 89.91% | 1.68% | 17.99% | 570/176/3/125 |
| SFace fast path + AuraFace review | global calibration | 690/874 | 83.77% | 66.13% | 99.10% | 80.26% | 88.69% | 2.80% | 19.74% | 439/139/4/108 |

![XQLFW cosine scores](../runs/verification-audit/XQLFW-similarities.png)

![XQLFW threshold sweep](../runs/verification-audit/XQLFW-threshold-sweep.png)

![XQLFW operating curves](../runs/verification-audit/XQLFW-operating-curves.png)

## Cascade routing


| Dataset | Policy | Operating point | Test pairs | Secondary routes | Raw fallbacks |
| --- | --- | --- | --- | --- | --- |
| CALFW | AdaFaceIR101 + FaceNet fallback | balanced | 914 | 0 | 21 |
| CALFW | AdaFaceIR101 + FaceNet fallback | fmr_1pct | 914 | 0 | 21 |
| CALFW | AdaFaceIR101 + EdgeFace review + FaceNet fallback | balanced | 914 | 9 | 21 |
| CALFW | AdaFaceIR101 + EdgeFace review + FaceNet fallback | fmr_1pct | 914 | 10 | 21 |
| CALFW | AuraFace + SFace review | balanced | 914 | 45 | 0 |
| CALFW | AuraFace + SFace review | fmr_1pct | 914 | 88 | 0 |
| CALFW | EdgeFace fast path + IR-101 review | balanced | 914 | 85 | 0 |
| CALFW | EdgeFace fast path + IR-101 review | fmr_1pct | 914 | 85 | 0 |
| CALFW | EdgeFace fast path + ArcFace review | balanced | 914 | 85 | 0 |
| CALFW | EdgeFace fast path + ArcFace review | fmr_1pct | 914 | 85 | 0 |
| CALFW | ArcFace + IR-101 fusion | balanced | 914 | 893 | 0 |
| CALFW | ArcFace + IR-101 fusion | fmr_1pct | 914 | 893 | 0 |
| CALFW | ArcFace + raw FaceNet fallback | balanced | 914 | 0 | 21 |
| CALFW | ArcFace + raw FaceNet fallback | fmr_1pct | 914 | 0 | 21 |
| CALFW | EdgeFace + IR-101 review + raw fallback | balanced | 914 | 85 | 21 |
| CALFW | EdgeFace + IR-101 review + raw fallback | fmr_1pct | 914 | 85 | 21 |
| CALFW | SFace fast path + AuraFace review | balanced | 914 | 90 | 0 |
| CALFW | SFace fast path + AuraFace review | fmr_1pct | 914 | 90 | 0 |
| XQLFW | AdaFaceIR101 + FaceNet fallback | balanced | 874 | 0 | 184 |
| XQLFW | AdaFaceIR101 + FaceNet fallback | fmr_1pct | 874 | 0 | 184 |
| XQLFW | AdaFaceIR101 + EdgeFace review + FaceNet fallback | balanced | 874 | 25 | 184 |
| XQLFW | AdaFaceIR101 + EdgeFace review + FaceNet fallback | fmr_1pct | 874 | 20 | 184 |
| XQLFW | AuraFace + SFace review | balanced | 874 | 114 | 0 |
| XQLFW | AuraFace + SFace review | fmr_1pct | 874 | 63 | 0 |
| XQLFW | EdgeFace fast path + IR-101 review | balanced | 874 | 84 | 0 |
| XQLFW | EdgeFace fast path + IR-101 review | fmr_1pct | 874 | 84 | 0 |
| XQLFW | EdgeFace fast path + ArcFace review | balanced | 874 | 84 | 0 |
| XQLFW | EdgeFace fast path + ArcFace review | fmr_1pct | 874 | 84 | 0 |
| XQLFW | ArcFace + IR-101 fusion | balanced | 874 | 690 | 0 |
| XQLFW | ArcFace + IR-101 fusion | fmr_1pct | 874 | 690 | 0 |
| XQLFW | ArcFace + raw FaceNet fallback | balanced | 874 | 0 | 184 |
| XQLFW | ArcFace + raw FaceNet fallback | fmr_1pct | 874 | 0 | 184 |
| XQLFW | EdgeFace + IR-101 review + raw fallback | balanced | 874 | 84 | 184 |
| XQLFW | EdgeFace + IR-101 review + raw fallback | fmr_1pct | 874 | 84 | 184 |
| XQLFW | SFace fast path + AuraFace review | balanced | 874 | 104 | 0 |
| XQLFW | SFace fast path + AuraFace review | fmr_1pct | 874 | 104 | 0 |

The secondary-route count records completed secondary scoring routes. Completed raw fallback attempts have their own count.

## Effect of training the embedding head

Changes below are measured in percentage points on the same held-out pairs. A positive FMR change means more impostors were accepted.

| Dataset | Model | Learned scales | Correct/attempt pp | FMR pp | FNMR pp |
| --- | --- | --- | --- | --- | --- |
| CALFW | SFace | 128 | +0.11 | -1.19 | +0.14 |
| CALFW | FaceNet | 512 | +3.83 | +2.38 | -5.38 |
| CALFW | AdaFace | 512 | +1.86 | +3.57 | -3.17 |
| CALFW | EdgeFace | 512 | -0.44 | +0.60 | +0.41 |
| CALFW | AuraFace | 512 | -3.28 | -1.19 | +4.41 |
| CALFW | AdaFaceIR101 | 512 | -0.44 | -0.60 | +0.69 |
| CALFW | ArcFace | 512 | -0.11 | -1.79 | +0.55 |
| XQLFW | SFace | 128 | +0.34 | +0.00 | -0.55 |
| XQLFW | FaceNet | 512 | +3.66 | +6.29 | -7.50 |
| XQLFW | AdaFace | 512 | -3.20 | +4.20 | +4.02 |
| XQLFW | EdgeFace | 512 | +0.57 | +1.40 | -1.28 |
| XQLFW | AuraFace | 512 | -3.20 | +5.59 | +3.66 |
| XQLFW | AdaFaceIR101 | 512 | -0.69 | +1.40 | +0.73 |
| XQLFW | ArcFace | 512 | -0.92 | +2.80 | +0.73 |

## Cross-dataset cutoff transfer

Each cutoff is calibrated using scored pairs from the source benchmark. The target rows labeled as independent omit every target pair containing a source identity. This controls overlap in the benchmark pair lists. Encoder training provenance remains a separate question.

| Calibration | Target | Subset | Model | Correct/attempt | FMR | FNMR |
| --- | --- | --- | --- | --- | --- | --- |
| CALFW | XQLFW | all pairs | AdaFace | 66.57% | 1.43% | 33.67% |
| CALFW | XQLFW | identities absent from source | AdaFace | 66.70% | 1.80% | 32.38% |
| CALFW | XQLFW | all pairs | AdaFaceIR101 | 71.87% | 0.25% | 21.57% |
| CALFW | XQLFW | identities absent from source | AdaFaceIR101 | 70.54% | 0.45% | 23.50% |
| CALFW | XQLFW | all pairs | ArcFace | 73.60% | 0.08% | 17.38% |
| CALFW | XQLFW | identities absent from source | ArcFace | 72.46% | 0.00% | 18.80% |
| CALFW | XQLFW | all pairs | AuraFace | 55.88% | 1.10% | 60.85% |
| CALFW | XQLFW | identities absent from source | AuraFace | 57.58% | 1.35% | 57.70% |
| CALFW | XQLFW | all pairs | EdgeFace | 72.15% | 0.53% | 20.56% |
| CALFW | XQLFW | identities absent from source | EdgeFace | 71.40% | 0.45% | 21.15% |
| CALFW | XQLFW | all pairs | FaceNet | 62.90% | 2.82% | 41.46% |
| CALFW | XQLFW | identities absent from source | FaceNet | 63.72% | 3.38% | 38.64% |
| CALFW | XQLFW | all pairs | SFace | 66.88% | 0.78% | 33.54% |
| CALFW | XQLFW | identities absent from source | SFace | 66.89% | 0.68% | 33.16% |
| XQLFW | CALFW | all pairs | AdaFace | 83.88% | 22.62% | 5.96% |
| XQLFW | CALFW | identities absent from source | AdaFace | 90.26% | 22.22% | 7.03% |
| XQLFW | CALFW | all pairs | AdaFaceIR101 | 88.62% | 13.11% | 5.79% |
| XQLFW | CALFW | identities absent from source | AdaFaceIR101 | 91.17% | 11.11% | 7.29% |
| XQLFW | CALFW | all pairs | ArcFace | 90.93% | 7.73% | 6.44% |
| XQLFW | CALFW | identities absent from source | ArcFace | 90.60% | 8.89% | 8.18% |
| XQLFW | CALFW | all pairs | AuraFace | 81.82% | 27.66% | 5.14% |
| XQLFW | CALFW | identities absent from source | AuraFace | 91.17% | 26.67% | 5.50% |
| XQLFW | CALFW | all pairs | EdgeFace | 89.55% | 9.98% | 7.02% |
| XQLFW | CALFW | identities absent from source | EdgeFace | 90.15% | 10.00% | 8.57% |
| XQLFW | CALFW | all pairs | FaceNet | 78.72% | 31.98% | 7.15% |
| XQLFW | CALFW | identities absent from source | FaceNet | 88.56% | 34.44% | 7.54% |
| XQLFW | CALFW | all pairs | SFace | 81.60% | 27.90% | 5.35% |
| XQLFW | CALFW | identities absent from source | SFace | 90.83% | 27.78% | 5.75% |

## Runtime and footprint

CPU environment was AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD, with 8 physical cores, 16 logical CPUs and 31.3 GiB RAM. Runtime versions were Python 3.11.4, PyTorch 2.11.0+cu128, and OpenCV 4.13.0. PyTorch and ONNX Runtime used four intra-op threads. OpenCV used two threads.

Fresh CPU processes each run the same 24 eligible CALFW pairs. Model load measures checkpoint initialization after imports and after shared detector and aligner initialization. Recognizer counts and checkpoint sizes cover the encoding models listed in that row. Process RSS includes the shared components. First pair includes the initial forward pass. Warm processing includes JPEG decoding, face detection and alignment when applicable, two embeddings and scoring. JPEGs are read into memory ahead of the timed workload to remove cross-model disk-cache bias. Use the encoder-stage columns in cpu_profile.csv to compare model compute. CPU milliseconds sum compute time across threads. Effective cores divide process CPU time by wall time. Host CPU percent divides effective cores by all logical CPUs. RSS is process working set and includes runtime allocations. MiB uses 1,048,576 bytes. The FaceNet fallback row uses 24 detection-rejected pairs. The review rows force the secondary model on all 24 eligible pairs to measure the two-encoder route. Each route row loads both encoders. ONNX counts describe floating-point initializer elements and PyTorch counts describe network parameters. Hardware and stage-level breakdowns are in the run directory.

| Model | Parameters / initializers | Weight MiB | Load ms | First pair ms | p50 ms | p95 ms | CPU ms | Cores | Host CPU % | Warm RSS MiB | Peak RSS MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SFace | 9,667,074 | 36.90 | 66.07 | 90.86 | 65.30 | 67.18 | 100.91 | 1.55 | 9.68 | 626.46 | 703.06 |
| FaceNet | 23,482,624 | 106.71 | 348.99 | 92.31 | 71.84 | 75.47 | 277.99 | 3.84 | 23.98 | 755.79 | 804.98 |
| AdaFace | 24,020,352 | 91.70 | 216.88 | 76.63 | 62.89 | 64.41 | 251.30 | 4.01 | 25.03 | 677.24 | 925.10 |
| EdgeFace | 1,770,492 | 6.84 | 4412.91 | 33.21 | 24.47 | 25.84 | 104.17 | 4.27 | 26.71 | 683.62 | 772.29 |
| AuraFace | 65,156,288 | 248.62 | 485.64 | 165.44 | 164.50 | 175.95 | 623.70 | 3.76 | 23.52 | 846.01 | 1365.01 |
| AdaFaceIR101 | 65,150,912 | 248.89 | 727.49 | 261.30 | 238.25 | 244.72 | 913.41 | 3.83 | 23.96 | 841.26 | 1088.18 |
| ArcFace | 43,590,976 | 166.31 | 234.93 | 95.10 | 94.58 | 96.98 | 370.44 | 3.94 | 24.63 | 760.38 | 1114.46 |
| YuNet | 53,112 | 0.22 | 5.71 | 12.74 | 9.77 | 10.41 | 16.93 | 1.73 | 10.80 | 506.75 | 516.91 |
| AdaFaceIR101 with FaceNet fallback route | 88,633,536 | 355.61 | 961.60 | 88.22 | 70.56 | 73.39 | 285.16 | 4.07 | 25.43 | 991.07 | 1047.35 |
| AdaFaceIR101 with EdgeFace review route | 66,921,404 | 255.73 | 5249.32 | 272.63 | 255.68 | 261.26 | 976.56 | 3.82 | 23.90 | 959.65 | 1236.92 |
| AuraFace with SFace review route | 74,823,362 | 285.52 | 481.73 | 262.43 | 220.41 | 225.08 | 785.16 | 3.56 | 22.24 | 925.46 | 1444.52 |
| ArcFace with EdgeFace review route | 45,361,468 | 173.14 | 4946.56 | 126.12 | 102.13 | 107.99 | 669.92 | 6.54 | 40.85 | 896.30 | 1254.91 |
| ArcFace with IR-101 fusion route | 108,741,888 | 415.20 | 957.49 | 336.38 | 311.13 | 320.16 | 1473.96 | 4.72 | 29.51 | 1054.54 | 1413.02 |
| ArcFace with FaceNet fallback route | 67,073,600 | 273.02 | 523.80 | 86.29 | 70.41 | 73.28 | 284.51 | 4.04 | 25.24 | 945.80 | 1286.40 |

![CPU comparison](../runs/verification-audit/cpu-comparison.png)

![Held-out accuracy versus warm CPU latency](../runs/verification-audit/accuracy-latency.png)

A synchronized in-process burst test measures wait for a single service lock, processing under that lock and response time from arrival. It excludes HTTP upload and transport. Each burst width uses four repeats. Process CPU time per request under load is recorded in the queue CSV.

| Model | Concurrent | p95 queue ms | p95 service ms | p95 response ms | Median req/s |
| --- | --- | --- | --- | --- | --- |
| SFace | 1 | 0.00 | 69.22 | 69.22 | 14.92 |
| SFace | 2 | 66.12 | 66.09 | 131.31 | 15.41 |
| SFace | 4 | 195.09 | 67.23 | 259.01 | 15.52 |
| SFace | 8 | 453.13 | 66.93 | 518.24 | 15.43 |
| FaceNet | 1 | 0.00 | 82.84 | 82.84 | 12.80 |
| FaceNet | 2 | 85.23 | 85.77 | 163.61 | 13.38 |
| FaceNet | 4 | 234.97 | 84.68 | 312.61 | 13.65 |
| FaceNet | 8 | 527.11 | 93.40 | 609.85 | 13.25 |
| AdaFace | 1 | 0.00 | 71.30 | 71.30 | 14.65 |
| AdaFace | 2 | 66.07 | 68.51 | 134.22 | 15.85 |
| AdaFace | 4 | 202.55 | 71.43 | 268.86 | 15.36 |
| AdaFace | 8 | 472.18 | 80.42 | 539.73 | 14.80 |
| EdgeFace | 1 | 0.00 | 35.51 | 35.51 | 31.59 |
| EdgeFace | 2 | 34.08 | 35.23 | 66.32 | 31.08 |
| EdgeFace | 4 | 100.09 | 37.21 | 133.37 | 31.72 |
| EdgeFace | 8 | 232.16 | 41.63 | 265.56 | 30.08 |
| AuraFace | 1 | 0.00 | 165.29 | 165.29 | 6.13 |
| AuraFace | 2 | 162.44 | 163.26 | 321.77 | 6.24 |
| AuraFace | 4 | 493.86 | 168.66 | 658.99 | 6.10 |
| AuraFace | 8 | 1163.89 | 172.19 | 1328.83 | 6.02 |
| AdaFaceIR101 | 1 | 0.00 | 265.19 | 265.19 | 4.13 |
| AdaFaceIR101 | 2 | 246.22 | 246.21 | 483.64 | 4.26 |
| AdaFaceIR101 | 4 | 709.19 | 251.60 | 937.75 | 4.38 |
| AdaFaceIR101 | 8 | 1572.18 | 252.45 | 1790.94 | 4.47 |
| ArcFace | 1 | 0.00 | 96.53 | 96.53 | 10.64 |
| ArcFace | 2 | 95.66 | 96.21 | 188.70 | 10.72 |
| ArcFace | 4 | 283.13 | 95.87 | 376.76 | 10.64 |
| ArcFace | 8 | 648.81 | 95.71 | 742.68 | 10.77 |
| YuNet | 1 | 0.00 | 10.44 | 10.44 | 100.86 |
| YuNet | 2 | 10.21 | 10.45 | 19.96 | 102.68 |
| YuNet | 4 | 30.01 | 10.46 | 39.23 | 102.94 |
| YuNet | 8 | 68.23 | 10.28 | 77.81 | 102.58 |
| AdaFaceIR101 with FaceNet fallback route | 1 | 0.00 | 84.55 | 84.55 | 12.98 |
| AdaFaceIR101 with FaceNet fallback route | 2 | 85.88 | 85.86 | 166.03 | 13.59 |
| AdaFaceIR101 with FaceNet fallback route | 4 | 237.12 | 87.12 | 313.06 | 13.51 |
| AdaFaceIR101 with FaceNet fallback route | 8 | 532.19 | 95.22 | 623.82 | 13.34 |
| AdaFaceIR101 with EdgeFace review route | 1 | 0.00 | 285.31 | 285.31 | 3.77 |
| AdaFaceIR101 with EdgeFace review route | 2 | 274.83 | 287.65 | 556.12 | 3.85 |
| AdaFaceIR101 with EdgeFace review route | 4 | 790.53 | 280.19 | 1049.87 | 3.93 |
| AdaFaceIR101 with EdgeFace review route | 8 | 1744.15 | 283.35 | 1991.20 | 4.02 |
| AuraFace with SFace review route | 1 | 0.00 | 223.09 | 223.09 | 4.58 |
| AuraFace with SFace review route | 2 | 219.96 | 221.96 | 439.03 | 4.60 |
| AuraFace with SFace review route | 4 | 663.73 | 222.44 | 885.48 | 4.54 |
| AuraFace with SFace review route | 8 | 1554.96 | 227.24 | 1776.24 | 4.50 |
| ArcFace with EdgeFace review route | 1 | 0.00 | 147.86 | 147.86 | 8.37 |
| ArcFace with EdgeFace review route | 2 | 138.68 | 143.70 | 261.48 | 8.28 |
| ArcFace with EdgeFace review route | 4 | 358.01 | 142.59 | 481.95 | 8.93 |
| ArcFace with EdgeFace review route | 8 | 801.79 | 140.40 | 921.72 | 8.80 |
| ArcFace with IR-101 fusion route | 1 | 0.00 | 338.65 | 338.66 | 3.15 |
| ArcFace with IR-101 fusion route | 2 | 342.70 | 350.21 | 680.59 | 3.11 |
| ArcFace with IR-101 fusion route | 4 | 1022.57 | 358.69 | 1339.48 | 3.07 |
| ArcFace with IR-101 fusion route | 8 | 2193.01 | 346.31 | 2503.15 | 3.19 |
| ArcFace with FaceNet fallback route | 1 | 0.00 | 98.08 | 98.08 | 11.40 |
| ArcFace with FaceNet fallback route | 2 | 93.42 | 93.36 | 181.89 | 11.99 |
| ArcFace with FaceNet fallback route | 4 | 260.77 | 97.55 | 344.83 | 12.38 |
| ArcFace with FaceNet fallback route | 8 | 563.19 | 103.48 | 655.49 | 12.70 |

## Independent verification

The seven encoders produced new embeddings and all metric tables were recalculated. The common scoring inputs use the archived crops so score replication can isolate model and metric differences from upstream pixel changes. The detector and aligner also ran independently from raw images, and the audit compared every resulting crop. The held-out files preserve pair identifiers, scores where available, and decisions. An independent confusion-matrix calculation reconstructs reported fold and held-out metrics. A brute-force threshold check covers tied scores, the reject-all endpoint and calibration FMR limits.

| Dataset | Verified crops | Crops with changed pixels | Max channel delta | Largest mean per-crop channel delta | Raw duplicate groups across splits |
| --- | --- | --- | --- | --- | --- |
| CALFW | 7077 | 7077 | 4 | 0.2323 | 0 |
| XQLFW | 6520 | 0 | 0 | 0.0000 | 0 |


| Dataset | Original model | Scored pairs | Max cosine delta | Deltas > 0.0001 |
| --- | --- | --- | --- | --- |
| CALFW | AdaFace | 5872 | 0.00000000 | 0 |
| CALFW | AdaFaceIR101 | 5872 | 0.00000000 | 0 |
| CALFW | AuraFace | 5872 | 0.00000000 | 0 |
| CALFW | EdgeFace | 5872 | 0.00000000 | 0 |
| CALFW | FaceNet | 5872 | 0.00000000 | 0 |
| CALFW | SFace | 5872 | 0.00000000 | 0 |
| XQLFW | AdaFace | 4833 | 0.00000000 | 0 |
| XQLFW | AdaFaceIR101 | 4833 | 0.00000000 | 0 |
| XQLFW | AuraFace | 4833 | 0.00000000 | 0 |
| XQLFW | EdgeFace | 4833 | 0.00000000 | 0 |
| XQLFW | FaceNet | 4833 | 0.00000000 | 0 |
| XQLFW | SFace | 4833 | 0.00000000 | 0 |

### Paired estimates

The same held-out pairs are used for all model comparisons. Approximate 95% intervals resample identities with the same weights across models. A genuine pair receives its identity weight once. An impostor pair receives the product of its two weights. The 2,000 replicates reflect test-sample variation conditional on the fitted settings. Intervals are exploratory and unadjusted for multiple comparisons. [NIST ROC uncertainty](https://www.nist.gov/publications/validation-nonparametric-two-sample-bootstrap-roc-analysis-large-datasets) · [Owen, pigeonhole bootstrap](https://projecteuclid.org/journals/annals-of-applied-statistics/volume-1/issue-2/The-pigeonhole-bootstrap/10.1214/07-AOAS122.full)

| Dataset | Policy | Change against frozen IR-101, pp | Approximate 95% interval, pp |
| --- | --- | --- | --- |
| CALFW | ArcFace | -0.22 | -1.34 to +0.58 |
| CALFW | AdaFaceIR101 + FaceNet fallback | +1.75 | +0.92 to +2.79 |
| CALFW | AdaFaceIR101 + EdgeFace review + FaceNet fallback | +1.97 | +0.96 to +3.08 |
| CALFW | AuraFace + SFace review | -2.84 | -5.42 to -0.89 |
| CALFW | EdgeFace fast path + IR-101 review | -0.44 | -1.67 to +0.51 |
| CALFW | EdgeFace fast path + ArcFace review | -0.88 | -2.38 to +0.12 |
| CALFW | ArcFace + IR-101 fusion | +0.11 | -0.65 to +0.64 |
| CALFW | ArcFace + raw FaceNet fallback | +0.77 | -0.57 to +2.15 |
| CALFW | EdgeFace + IR-101 review + raw fallback | +0.88 | -0.67 to +2.41 |
| CALFW | SFace fast path + AuraFace review | -2.63 | -4.83 to -0.90 |
| XQLFW | ArcFace | +2.63 | +1.22 to +4.32 |
| XQLFW | AdaFaceIR101 + FaceNet fallback | +17.51 | +14.20 to +21.24 |
| XQLFW | AdaFaceIR101 + EdgeFace review + FaceNet fallback | +18.08 | +14.71 to +21.94 |
| XQLFW | AuraFace + SFace review | -12.47 | -15.74 to -9.69 |
| XQLFW | EdgeFace fast path + IR-101 review | +1.26 | +0.11 to +2.60 |
| XQLFW | EdgeFace fast path + ArcFace review | +3.89 | +2.09 to +5.81 |
| XQLFW | ArcFace + IR-101 fusion | +2.63 | +1.44 to +4.01 |
| XQLFW | ArcFace + raw FaceNet fallback | +15.68 | +12.38 to +19.47 |
| XQLFW | EdgeFace + IR-101 review + raw fallback | +16.70 | +13.43 to +20.61 |
| XQLFW | SFace fast path + AuraFace review | -6.29 | -8.40 to -4.23 |

In a CALFW sensitivity rerun, IR-101 rescored all pairs on the freshly rebuilt crops. The largest cosine change was 0.003964. At the fixed original cutoff, 0 of 893 scored held-out decisions changed.

## Localhost HTTP upload benchmark

The actual FastAPI app ran in its own process with one server worker. A warmed multipart image pair was sent for each of the two production scoring routes. Four bursts were measured at each concurrency. Client latency covers connection, upload, queueing, work and the response body. The server processing timer starts after its shared model lock is acquired and includes image decoding.

| Scoring route | Concurrent | Requests | Client p95 ms | Server processing p50 ms | Median req/s |
| --- | --- | --- | --- | --- | --- |
| AdaFaceIR101 | 1 | 4 | 251.6 | 245.9 | 4.02 |
| AdaFaceIR101 | 2 | 8 | 488.6 | 224.4 | 4.41 |
| AdaFaceIR101 | 4 | 16 | 968.8 | 229.1 | 4.32 |
| AdaFaceIR101 | 8 | 32 | 1816.9 | 224.2 | 4.41 |
| AdaFaceIR101 | 16 | 64 | 3631.9 | 227.5 | 4.39 |
| FaceNet | 1 | 4 | 93.8 | 78.1 | 12.00 |
| FaceNet | 2 | 8 | 158.8 | 75.6 | 12.93 |
| FaceNet | 4 | 16 | 329.6 | 79.8 | 12.41 |
| FaceNet | 8 | 32 | 662.5 | 78.8 | 12.27 |
| FaceNet | 16 | 64 | 1298.6 | 82.0 | 11.94 |

## Earlier project results

The earlier CALFW run reported 5,714/6,000 (95.23%) for IR-101 plus FaceNet, with 37 false matches and 249 missed matches. EdgeFace review at ±0.02 gave 5,711 correct, 28 false matches and 261 misses. At ±0.04 it gave 5,709 correct, 20 false matches and 271 misses. Those settings were originally calibrated on CALFW. The archived 95.23% figure used pair-fold calibration with possible identity overlap. Replaying the frozen score files recreated all five saved review-width tables. The earlier localhost test used one warmed pair and two bursts per setting. Four workers × four threads completed a burst of four in 0.520 s (7.69 comparisons/s), versus 1.313 s with one worker.

## Checkpoints and interpretation

- **AdaFace IR-18 and IR-101** use the WebFace4M checkpoints. AdaFace uses a quality-adaptive training margin. The published model is available for noncommercial research. [AdaFace repository](https://github.com/mk-minchul/AdaFace)
- **AuraFace v1** is the permissive higher-capacity candidate tested here. Its publisher labels the weights Apache 2.0. [AuraFace model card](https://huggingface.co/fal/AuraFace-v1)
- **SFace** supplies a light OpenCV encoder and the common aligner. Its model directory lists Apache 2.0. [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)
- **EdgeFace XS gamma 0.6** is a compact hybrid architecture. **FaceNet InceptionResnetV1** uses the VGGFace2 checkpoint. The local EdgeFace checkpoint matches the SHA-256 of Idiap's CC BY-NC-SA 4.0 release. FaceNet's MIT code terms do not establish the exact checkpoint's redistribution grant. [Idiap EdgeFace checkpoint and hash](https://huggingface.co/Idiap/EdgeFace-XS-GAMMA/blob/main/edgeface_xs_gamma_06.pt) · [FaceNet implementation](https://github.com/timesler/facenet-pytorch)
- **ArcFace R50** uses InsightFace buffalo_l w600k_r50. InsightFace publishes MIT code and limits its public pretrained packages to noncommercial research by default. AuraFace uses an ArcFace-style loss with separately released weights. [ArcFace paper](https://arxiv.org/abs/1801.07698) · [InsightFace weights and terms](https://github.com/deepinsight/insightface)
- **Additional research candidates.** GhostFaceNets and CVLFace publish code and checkpoints. GhostFaceNets targets compact encoders. CVLFace publishes larger architectures and benchmark results. Neither was measured locally, and each checkpoint requires its own terms review. GhostFaceNets is the compact comparison for EdgeFace. A published CVLFace R100 or transformer is a capacity comparison for IR-101. Idiap HyperFace 50k StyleGAN publishes an MIT-tagged synthetic-data IR-50 checkpoint. [HyperFace checkpoint](https://huggingface.co/Idiap/HyperFace-50k-StyleGAN) · [GhostFaceNets](https://github.com/HamadYA/GhostFaceNets) · [CVLFace](https://github.com/mk-minchul/CVLface)

Accuracy, precision, recall, F1, FMR and FNMR use scored pairs. Precision is the genuine share of accepted pairs, recall the accepted share of genuine pairs, and F1 their harmonic mean. FMR is accepted impostors divided by scored impostors. FNMR is rejected genuine pairs divided by scored genuine pairs. The audit CSV also gives false matches per impostor attempt and genuine rejection or abstention per genuine attempt. These expose errors that conditional rates omit. EER linearly interpolates the crossing of FMR and FNMR on the scored pairs. Correct per attempt counts abstentions in its denominator. The machine-readable metrics also contain specificity, balanced accuracy, area under the ROC curve, average precision and interpolated EER for continuous scores. Precision depends on the benchmark's class mix. These public benchmarks do not establish results on student photos or verify liveness. A center crop can contain multiple faces or no face, so higher fallback coverage alone does not validate that policy for identity decisions. [NIST 1:1 face verification evaluation](https://pages.nist.gov/frvt/html/frvt11.html)

## Reproduce

From the project root, use the CUDA Python environment to run `current/study_prepare_xqlfw.py`, then `current/prepare_faces.py --dataset datasets/XQLFW --out runs/XQLFW-fresh`, `current/study_embeddings.py`, `current/study_evaluate.py`, `current/study_profile.py`, `current/study_plots.py` and `current/study_report.py`, in order.

Run artifacts include the pair-fold and held-out metric CSVs, saved diagonal heads, threshold transfer, coverage counts, stage timing, burst latency, checkpoint hashes and plots.

### Audit rerun commands

The official ArcFace R50 ONNX is the w600k_r50.onnx member of buffalo_l.zip. Extract only that recognition checkpoint as models/comparison/ArcFace-R50-buffalo_l.onnx. Use the existing CALFW and XQLFW reference crop folders for the embedding replay and rebuild both detector manifests independently for the integrity check.

```powershell
$env:FACE_STUDY_OUT = 'runs/verification-audit'
$python = '.venv-cuda/Scripts/python.exe'
New-Item -ItemType Directory -Force $env:FACE_STUDY_OUT | Out-Null
& $python current/prepare_faces.py --dataset datasets/CALFW --out (Join-Path $env:FACE_STUDY_OUT prepare-CALFW)
& $python current/prepare_faces.py --dataset datasets/XQLFW --out (Join-Path $env:FACE_STUDY_OUT prepare-XQLFW)
& $python current/study_embeddings.py
& $python current/study_evaluate.py
& $python current/study_integrity.py
& $python current/study_profile.py
& $python current/study_api_audit.py
& $python current/study_plots.py
& $python current/study_report.py
```

The embedding script resumes by skipping caches already present in its output directory. For a fresh replay, point FACE_STUDY_OUT to an empty audit directory before running. The integrity check compares against the archived prior study and records source and output hashes. The CALFW mirror and the crop-sensitivity cache are optional audit inputs.

### Candidate combinations for a fresh benchmark

- **Research accuracy:** ArcFace R50 and IR-101 score fusion has a measured two-encoder compute cost. Use ID-disjoint calibration before comparing it with the cheaper EdgeFace-to-ArcFace review gate.
- **Permissive-weight baseline:** the measured SFace-to-AuraFace gate can be compared with SFace-to-HyperFace after integrating Idiap's checkpoint. These gates save compute only when the primary path handles a substantial fraction of requests.
- **Detection recovery:** compare a second landmark detector against manual review or a retake when YuNet abstains. Keep multi-face cases separate from no-face cases. Measure recovered genuine decisions and added false matches by route. The current raw FaceNet fallback remains a research comparator.
