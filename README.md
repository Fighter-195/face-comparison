# Face comparison

The original demo used YuNet and SFace to compare two photos. The follow-up asks what happens when we require one face per photo, compare five recognizers on the same age-gap pairs, and use a second model on only the cases where it helps.

## CALFW follow-up

CALFW has 6,000 labeled pairs across ten folds. Half show the same person across an age gap and half show different people. CFP adds 7,000 frontal-to-frontal pairs and 7,000 frontal-to-profile pairs as a separate pose test. [CALFW paper](https://arxiv.org/abs/1708.08197) · [CALFW data mirror](https://huggingface.co/datasets/marcelohaps/calfw) · [CFP paper](https://doi.org/10.1109/WACV.2016.7477558) · [CFP archive mirror](https://github.com/kayamin/DR-GAN/tree/a8b81a65c1d8ac8f34a71acb5f4e43ddae91f610/cfp-dataset)

1. YuNet detects faces at 0.85 confidence. A photo passes with exactly one detection. Its landmarks align the crop.
2. Each recognizer turns the crop into an embedding. Cosine similarity gives the pair score. Scores at or above the model's cutoff count as matches. Each cutoff is fitted on nine folds and checked on the tenth.
3. The review rule calls AdaFace for EdgeFace scores close to the threshold. It can reverse a provisional accept or reject. The separate fallback experiment uses center crops only when YuNet blocked the pair.

| CALFW rule | Overall accuracy | False matches | Missed matches | Second-model pairs |
| --- | ---: | ---: | ---: | ---: |
| EdgeFace after YuNet | 91.93% | 71 | 285 | 0 |
| Review all EdgeFace rejects with AdaFace | 92.00% | 78 | 274 | 3,150 |
| Review borderline accepts and rejects with AdaFace | 92.17% | 57 | 285 | 157 |
| Borderline review plus FaceNet on YuNet-blocked pairs | 93.80% | 68 | 304 | 157 reviewed + 128 blocked |

Overall accuracy is correct decisions divided by all 6,000 pairs. The first three rules left 128 pairs unscored. FaceNet got 98 of those 128 right and added 11 false matches and 19 missed matches. A center crop bypasses the single-face check, so the fallback remains experimental. On the 5,872 pairs both methods scored, EdgeFace reached 93.94% with YuNet and alignment and 60.34% with center crops. Review counts are a proxy for extra model calls. Runtime savings were not measured.

### Benchmark files

```text
benchmark/
  prepare_calfw.py     Extract the CALFW photos used by the pair list
  prepare_cfp.py       Read the CFP archive and published pair lists
  dataset.py           Load pairs and find images
  prepare_faces.py     Run YuNet and align the face crops
  recognizers/         One model adapter per file
  test_models.py       Score each pair, reusing image embeddings
  evaluate_scores.py   Score the single-model decisions on held-out folds
  compare_cascade.py   Compare all-reject and borderline review rules
  compare_detector.py  Compare detection and center crops on the same pairs
  compare_fallback.py  Score only the pairs YuNet blocks
  results/             CSVs with summaries, individual scores and fold settings
```

Results are grouped by protocol. Start with [CALFW model results](benchmark/results/CALFW/summary-detected.csv), [CALFW review rules](benchmark/results/CALFW/cascade-summary.csv), [detector comparison](benchmark/results/detector-ablation.csv), and [CALFW fallback results](benchmark/results/CALFW/fallback-summary.csv). The folders also include the [frontal-to-frontal](benchmark/results/CFP-FF) and [frontal-to-profile](benchmark/results/CFP-FP) trials. [Submission report](benchmark/Report.docx)

### Reproduce the benchmark

Place `pairs.csv`, `raw.parquet` and optional `aligned.parquet` for CALFW under `data/CALFW`. Use the CALFW mirror's raw and aligned Parquet splits, renamed to match. From the repository root, use Python 3.11.

```powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r benchmark/requirements.txt
& $py -m pip install --no-deps facenet-pytorch==2.6.0
& $py benchmark/prepare_calfw.py data/CALFW
& $py benchmark/prepare_faces.py --project . --dataset data/CALFW --out runs/CALFW
& $py benchmark/test_models.py --project . --dataset data/CALFW --out runs/CALFW --models SFace FaceNet AdaFace EdgeFace AuraFace
& $py benchmark/test_models.py --project . --dataset data/CALFW --out runs/CALFW --mode raw --models SFace FaceNet AdaFace EdgeFace AuraFace
& $py benchmark/evaluate_scores.py runs/CALFW
& $py benchmark/compare_cascade.py runs/CALFW
& $py benchmark/compare_fallback.py runs/CALFW
& $py benchmark/compare_detector.py runs
```

For CFP, archive the mirror's `cfp-dataset` folder as a ZIP, then run `& $py benchmark/prepare_cfp.py data/CFP/mirror.zip data/CFP`. Use `data/CFP/FP` and `data/CFP/FF` in place of `data/CALFW` and give each protocol a separate run folder.

Download the checkpoints before running inference. The photos and weights live locally.

| Location | Source |
| --- | --- |
| `models/face_detection_yunet_2023mar.onnx` | [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) |
| `models/face_recognition_sface_2021dec.onnx` | [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) |
| `models/comparison/20180402-114759-vggface2.pt` | [FaceNet VGGFace2 weights](https://github.com/timesler/facenet-pytorch/releases/tag/v2.2.9) |
| `models/comparison/EdgeFace/` and `models/comparison/edgeface_xs_gamma_06.pt` | [EdgeFace code and checkpoints](https://github.com/otroshi/edgeface) |
| `models/comparison/AdaFace/` and `models/comparison/AdaFace-IR18-WebFace4M.safetensors` | [AdaFace code](https://github.com/mk-minchul/AdaFace) and [IR-18 weights](https://huggingface.co/minchul/cvlface_adaface_ir18_webface4m), save `model.safetensors` under the listed filename |
| `models/comparison/AuraFace-v1.onnx` | [AuraFace weights](https://huggingface.co/fal/AuraFace-v1/blob/main/glintr100.onnx), save `glintr100.onnx` under the listed filename |

For terminology and context, see [NIST verification metrics](https://pages.nist.gov/frvt/html/frvt11.html), the [AFW detector labels](https://www.cs.cmu.edu/~deva/papers/face/) and the [Goldilocks paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Wu_Goldilocks_Test_Sets_for_Face_Verification_CVPR_2026_paper.pdf).

## Original prototype

```text
Face_comparision/
  detect_face.py                   YuNet detector
  comparision.py                   Brute-force SFace baseline
  compare_faces_vectorized.py      NumPy score matrix
  compare_faces_conservative.py    Rule for ambiguous group-photo matches
  test_detection.py                YuNet confidence sweep
  test_matching.py                 Labeled pair benchmark
  test_sface_thresholds.py          SFace similarity sweep
  compare_for_langflow.py           Calls the baseline and returns JSON
  langflow_face_input.py           Chat Input with the OpenCV comparison
  face_comparison_ollama.json       Langflow flow with a visible Ollama block
```

## Setup

From the repo root, create a Python virtual environment named `.venv` and install `requirements.txt`. Download `face_detection_yunet_2023mar.onnx` and `face_recognition_sface_2021dec.onnx` into a `models` folder at the repo root. [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe Face_comparision\compare_for_langflow.py path\to\first.jpg path\to\second.jpg
```

## Original prototype tests

- **AFW** for detection. Put its JPG files and `anno.mat` in `testimages`. [AFW download page](https://www.cs.cmu.edu/~deva/papers/face/)
- **LFW development test split** for matching. Download the archive and pair labels, then point the scripts at the pair labels and a directory containing the JPG files. [LFW photos](https://figshare.com/articles/dataset/lfw/1419681) · [LFW development test labels](https://ndownloader.figshare.com/files/5976009)

| Test | Result |
| --- | --- |
| YuNet at 0.90 on AFW | 388/468 labeled faces detected, 155/205 exact photo counts |
| YuNet at 0.85 on AFW | 452/468 labeled faces detected, 176/205 exact photo counts |
| Brute force on LFW with YuNet at 0.85 and SFace at 0.30 | 985/1,000 correct, 8 false matches, 7 missed matches |
| Vectorized on the same LFW pairs | 985/1,000 correct, with similar end-to-end runtime |

AFW box matches use at least 0.50 intersection over union. The conservative method's ambiguity margin still needs testing on labeled group photos.

```powershell
.\.venv\Scripts\python.exe Face_comparision\test_detection.py 0.80 0.85 0.90
.\.venv\Scripts\python.exe Face_comparision\test_matching.py pairsDevTest.txt lfw-images
.\.venv\Scripts\python.exe Face_comparision\test_sface_thresholds.py pairsDevTest.txt lfw-images --method baseline
```

For the LFW commands, `lfw-images` can contain the extracted JPG files directly or retain the dataset's per-person folders.

## Langflow

Start Ollama with a local Qwen3 model, then import `Face_comparision/face_comparison_ollama.json` into Langflow 1.13. In **Chat Input**, set **Project Folder** to this repo's absolute path. In the middle **Ollama** block, select the model shown by `ollama list`. The export defaults to `qwen3-ey:latest`, the name used in the local demo.

Open **Playground**, attach two photos to one message, and type `Compare these photos.` **Chat Input** runs OpenCV and adds the verdict to the text prompt. The **Instructions** field controls how Qwen explains the result. The middle block runs Qwen in Ollama and passes the reply to **Chat Output**. [Langflow Chat Input and Output](https://docs.langflow.org/chat-input-and-output)
