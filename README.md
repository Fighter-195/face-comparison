# Cross-age face verification

Can two photos show the same person at different ages? This follow-up compares five models on 6,000 labeled CALFW photo pairs. Half are same-person pairs and half are different-person pairs.

## How it works

1. **Find the face.** YuNet looks for exactly one face in each photo and lines it up using facial landmarks such as the eyes and nose.
2. **Compare the faces.** EdgeFace turns each face into a list of numbers. Cosine similarity compares the two lists and gives a score. The score must reach a cutoff to count as a match. The cutoff was set on nine groups of pairs and tested on the tenth, rotating through all ten groups.
3. **Review close calls.** AdaFace checks scores near the cutoff. In a separate experiment, FaceNet used a square from the middle of each photo when YuNet could not produce a usable face crop.

## Results

| CALFW approach | Overall accuracy | False matches | Missed matches | Pairs sent for an extra check |
| --- | ---: | ---: | ---: | ---: |
| EdgeFace alone | 91.93% | 71 | 285 | 0 |
| AdaFace checks every EdgeFace rejection | 92.00% | 78 | 274 | 3,150 |
| AdaFace checks close calls on both sides | 92.17% | 57 | 285 | 157 |
| Close-call review plus FaceNet fallback | 93.80% | 68 | 304 | 157 close calls and 128 blocked pairs |

Overall accuracy counts correct decisions out of all 6,000 pairs. The first three rows leave 128 pairs without a decision. FaceNet got 98 of those 128 right and added 11 false matches. The fallback skips the one-face check, so it stays experimental. The extra-check counts show how often another model was needed. Live runtime was not measured.

[Five-model results](benchmark/results/CALFW/summary-detected.csv) · [Second-model results](benchmark/results/CALFW/cascade-summary.csv) · [Detector comparison](benchmark/results/detector-ablation.csv) · [Fallback results](benchmark/results/CALFW/fallback-summary.csv)

## Where to look

- [Benchmark scripts and setup](benchmark/README.md) for the five-model comparison. Start with `prepare_faces.py` for detection, `test_models.py` for scores, and `compare_cascade.py` for the second check.
- [Original two-photo prototype](Face_comparision/README.md) for the earlier detector test, pair-by-pair comparison, and Langflow demo.
- [Supplementary pose results](benchmark/results) for the CFP frontal and profile trials.

[CALFW paper](https://arxiv.org/abs/1708.08197) · [CALFW dataset mirror](https://huggingface.co/datasets/marcelohaps/calfw)
