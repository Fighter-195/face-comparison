# Face verification benchmark

Archived six-encoder results. [Current mentor report](Face%20verification%20project%20and%20benchmark.md)

The study measures one-to-one verification of labeled image pairs. CALFW stresses age differences and XQLFW stresses quality differences. Both protocols contain 3,000 genuine and 3,000 impostor comparisons. [CALFW paper](https://arxiv.org/abs/1708.08197) · [XQLFW paper](https://arxiv.org/abs/2108.10290)

## Results against the 95% target

**CALFW.** AdaFaceIR101 + EdgeFace review + FaceNet fallback (cascade) led with 93.65% correct per attempt, 93.65% on scored pairs and 100.00% coverage. It missed the 95% per-attempt target across 914 test pairs. FMR was 2.91% and FNMR was 7.14%. This is a retrospective comparison of the evaluated configurations.

**XQLFW.** AdaFaceIR101 + EdgeFace review + FaceNet fallback (cascade) led with 90.39% correct per attempt, 90.39% on scored pairs and 100.00% coverage. It missed the 95% per-attempt target across 874 test pairs. FMR was 10.06% and FNMR was 9.50%. This is a retrospective comparison of the evaluated configurations.

On XQLFW, the stricter cutoff for the three-stage cascade changed FMR from 10.06% to 2.23% and FNMR from 9.50% to 19.28%. EdgeFace had the lowest warm CPU p95 among the six encoders at 34.8 ms.

## Method

YuNet detects faces at confidence 0.85. Exactly one detection per image is required for the single-encoder path. SFace landmarks align each face, and each encoder uses its own input normalization. Unit-normalized embeddings are compared by cosine similarity. The fallback scores square center crops of both originals with FaceNet. The EdgeFace review uses a fixed ±0.02 band and AuraFace uses SFace review within ±0.03.

Published-fold results fit cutoffs on nine pair folds and apply them to the remaining fold. These pair folds can share identities. The original pretraining datasets were not audited for overlap with test identities. For the identity-disjoint study a deterministic identity hash partitions each dataset into approximately 55% fit, 20% calibration and 25% test by identity. Pairs crossing partitions are excluded. The frozen and fitted versions use identical test pairs. Each fitted head learns one scale per embedding dimension with regularized binary cross-entropy and 60 Adam steps. Encoder weights remain frozen.

The balanced cutoff maximizes calibration recall minus FMR. The stricter cutoff maximizes recall subject to at most 1% empirical calibration FMR for the relevant stage. Observed test FMR is reported and can exceed 1%, especially for cascades and small routed subsets. One error changes the measured rate by 100 divided by the number of scored trials in that class, in percentage points. Pairs can repeat identities, so pair counts overstate the number of independent observations. Raw transfer measures score-threshold portability between overlapping datasets.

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
| AdaFaceIR101 + FaceNet fallback | cascade | 914/914 | 93.44% | 93.44% | 99.42% | 92.45% | 95.81% | 2.33% | 7.55% | 686/168/4/56 |
| AdaFaceIR101 + EdgeFace review + FaceNet fallback | cascade | 914/914 | 93.65% | 93.65% | 99.28% | 92.86% | 95.96% | 2.91% | 7.14% | 689/167/5/53 |
| AuraFace + SFace review | cascade | 893/914 | 90.93% | 88.84% | 97.35% | 91.31% | 94.23% | 10.71% | 8.69% | 662/150/18/63 |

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
| AdaFaceIR101 + FaceNet fallback | cascade | 914/914 | 92.89% | 92.89% | 99.85% | 91.37% | 95.43% | 0.58% | 8.63% | 678/171/1/64 |
| AdaFaceIR101 + EdgeFace review + FaceNet fallback | cascade | 914/914 | 92.23% | 92.23% | 99.85% | 90.57% | 94.98% | 0.58% | 9.43% | 672/171/1/70 |
| AuraFace + SFace review | cascade | 893/914 | 81.52% | 79.65% | 99.47% | 77.66% | 87.22% | 1.79% | 22.34% | 563/165/3/162 |

![CALFW cosine scores](../runs/verification-study/CALFW-similarities.png)

![CALFW threshold sweep](../runs/verification-study/CALFW-threshold-sweep.png)

![CALFW operating curves](../runs/verification-study/CALFW-operating-curves.png)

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
| AdaFaceIR101 + FaceNet fallback | cascade | 874/874 | 89.82% | 89.82% | 97.20% | 89.78% | 93.34% | 10.06% | 10.22% | 624/161/18/71 |
| AdaFaceIR101 + EdgeFace review + FaceNet fallback | cascade | 874/874 | 90.39% | 90.39% | 97.22% | 90.50% | 93.74% | 10.06% | 9.50% | 629/161/18/66 |
| AuraFace + SFace review | cascade | 690/874 | 75.80% | 59.84% | 94.39% | 73.86% | 82.87% | 16.78% | 26.14% | 404/119/24/143 |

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
| AdaFaceIR101 + FaceNet fallback | cascade | 874/874 | 83.98% | 83.98% | 99.12% | 80.58% | 88.89% | 2.79% | 19.42% | 560/174/5/135 |
| AdaFaceIR101 + EdgeFace review + FaceNet fallback | cascade | 874/874 | 84.21% | 84.21% | 99.29% | 80.72% | 89.05% | 2.23% | 19.28% | 561/175/4/134 |
| AuraFace + SFace review | cascade | 690/874 | 60.72% | 47.94% | 98.59% | 51.19% | 67.39% | 2.80% | 48.81% | 280/139/4/267 |

![XQLFW cosine scores](../runs/verification-study/XQLFW-similarities.png)

![XQLFW threshold sweep](../runs/verification-study/XQLFW-threshold-sweep.png)

![XQLFW operating curves](../runs/verification-study/XQLFW-operating-curves.png)

## Cascade routing


| Dataset | Policy | Operating point | Test pairs | Secondary routes | Raw fallbacks |
| --- | --- | --- | --- | --- | --- |
| CALFW | AdaFaceIR101 + FaceNet fallback | balanced | 914 | 21 | 21 |
| CALFW | AdaFaceIR101 + FaceNet fallback | fmr_1pct | 914 | 21 | 21 |
| CALFW | AdaFaceIR101 + EdgeFace review + FaceNet fallback | balanced | 914 | 30 | 21 |
| CALFW | AdaFaceIR101 + EdgeFace review + FaceNet fallback | fmr_1pct | 914 | 31 | 21 |
| CALFW | AuraFace + SFace review | balanced | 914 | 66 | 0 |
| CALFW | AuraFace + SFace review | fmr_1pct | 914 | 109 | 0 |
| XQLFW | AdaFaceIR101 + FaceNet fallback | balanced | 874 | 184 | 184 |
| XQLFW | AdaFaceIR101 + FaceNet fallback | fmr_1pct | 874 | 184 | 184 |
| XQLFW | AdaFaceIR101 + EdgeFace review + FaceNet fallback | balanced | 874 | 209 | 184 |
| XQLFW | AdaFaceIR101 + EdgeFace review + FaceNet fallback | fmr_1pct | 874 | 204 | 184 |
| XQLFW | AuraFace + SFace review | balanced | 874 | 298 | 0 |
| XQLFW | AuraFace + SFace review | fmr_1pct | 874 | 247 | 0 |

The secondary-route count includes attempts assigned to the secondary branch. In the three-stage IR-101 policy it includes raw fallback attempts.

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
| XQLFW | SFace | 128 | +0.34 | +0.00 | -0.55 |
| XQLFW | FaceNet | 512 | +3.66 | +6.29 | -7.50 |
| XQLFW | AdaFace | 512 | -3.20 | +4.20 | +4.02 |
| XQLFW | EdgeFace | 512 | +0.57 | +1.40 | -1.28 |
| XQLFW | AuraFace | 512 | -3.20 | +5.59 | +3.66 |
| XQLFW | AdaFaceIR101 | 512 | -0.69 | +1.40 | +0.73 |

## Cross-dataset cutoff transfer

Each cutoff is calibrated using scored pairs from the source benchmark. The target rows labeled as independent omit every target pair containing a source identity. This controls overlap in the benchmark pair lists. Encoder training provenance remains a separate question.

| Calibration | Target | Subset | Model | Correct/attempt | FMR | FNMR |
| --- | --- | --- | --- | --- | --- | --- |
| CALFW | XQLFW | all pairs | AdaFace | 66.57% | 1.43% | 33.67% |
| CALFW | XQLFW | identities absent from source | AdaFace | 66.70% | 1.80% | 32.38% |
| CALFW | XQLFW | all pairs | AdaFaceIR101 | 71.87% | 0.25% | 21.57% |
| CALFW | XQLFW | identities absent from source | AdaFaceIR101 | 70.54% | 0.45% | 23.50% |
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

Fresh CPU processes each run the same 24 eligible CALFW pairs. Model load measures checkpoint initialization after imports and after shared detector and aligner initialization. Recognizer counts and checkpoint sizes cover the encoding models listed in that row. Process RSS includes the shared components. First pair includes the initial forward pass. Warm processing includes JPEG reads, face detection and alignment when applicable, two embeddings and scoring. JPEG read time includes filesystem cache effects. Use the encoder-stage columns in cpu_profile.csv to compare model compute. CPU milliseconds sum compute time across threads. Effective cores divide process CPU time by wall time. Host CPU percent divides effective cores by all logical CPUs. RSS is process working set and includes runtime allocations. MiB uses 1,048,576 bytes. The FaceNet fallback row uses 24 detection-rejected pairs. The review rows force the secondary model on all 24 eligible pairs to measure the two-encoder route. Each route row loads both encoders. ONNX counts describe floating-point initializer elements and PyTorch counts describe network parameters. Hardware and stage-level breakdowns are in the run directory.

| Model | Parameters / initializers | Weight MiB | Load ms | First pair ms | p50 ms | p95 ms | CPU ms | Cores | Host CPU % | Warm RSS MiB | Peak RSS MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SFace | 9,667,074 | 36.90 | 79.49 | 134.29 | 100.66 | 107.60 | 131.51 | 1.31 | 8.17 | 626.61 | 703.03 |
| FaceNet | 23,482,624 | 106.71 | 321.22 | 140.10 | 89.97 | 96.06 | 354.82 | 3.95 | 24.70 | 755.43 | 802.03 |
| AdaFace | 24,020,352 | 91.70 | 300.57 | 96.73 | 77.19 | 81.47 | 312.50 | 4.04 | 25.25 | 677.28 | 923.31 |
| EdgeFace | 1,770,492 | 6.84 | 4667.66 | 74.23 | 31.94 | 34.79 | 131.51 | 4.07 | 25.44 | 686.75 | 774.14 |
| AuraFace | 65,156,288 | 248.62 | 855.93 | 206.15 | 201.23 | 215.07 | 794.92 | 3.91 | 24.42 | 847.27 | 1366.27 |
| AdaFaceIR101 | 65,150,912 | 248.89 | 946.11 | 333.00 | 301.56 | 309.90 | 1167.32 | 3.89 | 24.31 | 841.30 | 1089.70 |
| YuNet | 53,112 | 0.22 | 7.04 | 16.44 | 13.26 | 14.10 | 21.48 | 1.62 | 10.14 | 506.75 | 517.04 |
| AdaFaceIR101 with FaceNet fallback route | 88,633,536 | 355.61 | 1197.99 | 133.01 | 97.51 | 102.42 | 372.40 | 3.83 | 23.94 | 993.47 | 1046.89 |
| AdaFaceIR101 with EdgeFace review route | 66,921,404 | 255.73 | 5243.24 | 337.25 | 307.34 | 313.40 | 1209.64 | 3.95 | 24.70 | 961.53 | 1241.39 |
| AuraFace with SFace review route | 74,823,362 | 285.52 | 519.95 | 320.50 | 283.18 | 289.57 | 1021.48 | 3.62 | 22.60 | 924.70 | 1444.41 |

![CPU comparison](../runs/verification-study/cpu-comparison.png)

![Held-out accuracy versus warm CPU latency](../runs/verification-study/accuracy-latency.png)

A synchronized in-process burst test measures wait for a single service lock, processing under that lock and response time from arrival. It excludes HTTP upload and transport. Each burst width uses four repeats. Process CPU time per request under load is recorded in the queue CSV.

| Model | Concurrent | p95 queue ms | p95 service ms | p95 response ms | Median req/s |
| --- | --- | --- | --- | --- | --- |
| SFace | 1 | 0.00 | 87.75 | 87.75 | 11.69 |
| SFace | 2 | 86.39 | 87.26 | 171.71 | 11.71 |
| SFace | 4 | 259.62 | 88.53 | 346.22 | 11.67 |
| SFace | 8 | 600.99 | 89.21 | 685.77 | 11.65 |
| FaceNet | 1 | 0.00 | 104.04 | 104.04 | 10.56 |
| FaceNet | 2 | 100.19 | 102.99 | 195.05 | 11.13 |
| FaceNet | 4 | 287.61 | 104.55 | 378.72 | 11.09 |
| FaceNet | 8 | 653.49 | 112.11 | 756.14 | 10.90 |
| AdaFace | 1 | 0.00 | 83.77 | 83.77 | 12.34 |
| AdaFace | 2 | 81.09 | 83.68 | 157.96 | 13.20 |
| AdaFace | 4 | 235.67 | 83.02 | 314.19 | 13.06 |
| AdaFace | 8 | 544.47 | 83.36 | 622.74 | 12.83 |
| EdgeFace | 1 | 0.00 | 43.88 | 43.88 | 24.46 |
| EdgeFace | 2 | 45.33 | 48.49 | 88.95 | 23.54 |
| EdgeFace | 4 | 122.18 | 43.05 | 163.85 | 25.31 |
| EdgeFace | 8 | 284.97 | 46.11 | 327.14 | 24.40 |
| AuraFace | 1 | 0.00 | 205.30 | 205.30 | 4.92 |
| AuraFace | 2 | 204.56 | 208.01 | 406.56 | 5.01 |
| AuraFace | 4 | 588.23 | 202.33 | 785.01 | 5.13 |
| AuraFace | 8 | 1458.48 | 216.12 | 1668.53 | 4.79 |
| AdaFaceIR101 | 1 | 0.00 | 312.55 | 312.55 | 3.30 |
| AdaFaceIR101 | 2 | 318.69 | 318.70 | 612.38 | 3.33 |
| AdaFaceIR101 | 4 | 871.87 | 299.47 | 1163.25 | 3.48 |
| AdaFaceIR101 | 8 | 1985.25 | 303.62 | 2267.68 | 3.53 |
| YuNet | 1 | 0.00 | 14.01 | 14.02 | 74.71 |
| YuNet | 2 | 13.01 | 14.51 | 27.40 | 74.40 |
| YuNet | 4 | 38.71 | 13.41 | 50.53 | 80.28 |
| YuNet | 8 | 89.15 | 13.82 | 102.22 | 78.10 |
| AdaFaceIR101 with FaceNet fallback route | 1 | 0.00 | 109.95 | 109.95 | 10.60 |
| AdaFaceIR101 with FaceNet fallback route | 2 | 99.96 | 101.70 | 191.54 | 11.26 |
| AdaFaceIR101 with FaceNet fallback route | 4 | 279.53 | 103.06 | 372.92 | 10.98 |
| AdaFaceIR101 with FaceNet fallback route | 8 | 626.25 | 109.94 | 722.01 | 11.14 |
| AdaFaceIR101 with EdgeFace review route | 1 | 0.00 | 303.62 | 303.62 | 3.32 |
| AdaFaceIR101 with EdgeFace review route | 2 | 309.47 | 309.48 | 600.67 | 3.34 |
| AdaFaceIR101 with EdgeFace review route | 4 | 919.25 | 322.97 | 1216.75 | 3.31 |
| AdaFaceIR101 with EdgeFace review route | 8 | 2081.26 | 315.43 | 2379.24 | 3.36 |
| AuraFace with SFace review route | 1 | 0.00 | 290.19 | 290.19 | 3.58 |
| AuraFace with SFace review route | 2 | 292.73 | 293.20 | 578.95 | 3.54 |
| AuraFace with SFace review route | 4 | 863.58 | 293.78 | 1154.64 | 3.48 |
| AuraFace with SFace review route | 8 | 1963.83 | 291.43 | 2247.65 | 3.56 |

## Earlier project results

The earlier CALFW run reported 5,714/6,000 (95.23%) for IR-101 plus FaceNet, with 37 false matches and 249 missed matches. EdgeFace review at ±0.02 gave 5,711 correct, 28 false matches and 261 misses. At ±0.04 it gave 5,709 correct, 20 false matches and 271 misses. Those settings were originally calibrated on CALFW. The earlier localhost test used one warmed pair and two bursts per setting. Four workers × four threads completed a burst of four in 0.520 s (7.69 comparisons/s), versus 1.313 s with one worker.

## Checkpoints and interpretation

- **AdaFace IR-18 and IR-101** use the WebFace4M checkpoints. AdaFace uses a quality-adaptive training margin. The published model is available for noncommercial research. [AdaFace repository](https://github.com/mk-minchul/AdaFace)
- **AuraFace v1** is the permissive higher-capacity candidate tested here. Its publisher labels the weights Apache 2.0. [AuraFace model card](https://huggingface.co/fal/AuraFace-v1)
- **SFace** supplies a light OpenCV encoder and the common aligner. Its model directory lists Apache 2.0. [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)
- **EdgeFace XS gamma 0.6** is a compact hybrid architecture. **FaceNet InceptionResnetV1** uses the VGGFace2 checkpoint. The repositories publish code terms. Exact pretrained redistribution rights still need independent confirmation. [EdgeFace](https://github.com/otroshi/edgeface) · [FaceNet implementation](https://github.com/timesler/facenet-pytorch)
- **Additional research candidates.** GhostFaceNets and CVLFace publish code and checkpoints. GhostFaceNets targets compact encoders. CVLFace publishes larger architectures and benchmark results. Neither was measured locally, and each checkpoint requires its own terms review. [GhostFaceNets](https://github.com/HamadYA/GhostFaceNets) · [CVLFace](https://github.com/mk-minchul/CVLface)

Accuracy, precision, recall, F1, FMR and FNMR use scored pairs. Precision is the genuine share of accepted pairs, recall the accepted share of genuine pairs, and F1 their harmonic mean. FMR is accepted impostors divided by scored impostors. FNMR is rejected genuine pairs divided by scored genuine pairs. Correct per attempt counts abstentions in its denominator. The machine-readable metrics also contain specificity, balanced accuracy, area under the ROC curve, average precision and interpolated EER for continuous scores. Precision depends on the benchmark's class mix. These public benchmarks do not establish results on student photos or verify liveness. A center crop can contain multiple faces or no face, so higher fallback coverage alone does not validate that policy for identity decisions. [NIST 1:1 face verification evaluation](https://pages.nist.gov/frvt/html/frvt11.html)

## Reproduce

From the project root, use the CUDA Python environment to run `current/study_prepare_xqlfw.py`, then `current/prepare_faces.py --dataset datasets/XQLFW --out runs/XQLFW-fresh`, `current/study_embeddings.py`, `current/study_evaluate.py`, `current/study_profile.py`, `current/study_plots.py` and `current/study_report.py`, in order.

Run artifacts include the pair-fold and held-out metric CSVs, saved diagonal heads, threshold transfer, coverage counts, stage timing, burst latency, checkpoint hashes and plots.
