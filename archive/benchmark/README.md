# Run the benchmark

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

Dataset sources: [CALFW archive](https://huggingface.co/datasets/marcelohaps/calfw), [CFP archive mirror](https://github.com/kayamin/DR-GAN/tree/a8b81a65c1d8ac8f34a71acb5f4e43ddae91f610/cfp-dataset), and [CFP paper](https://doi.org/10.1109/WACV.2016.7477558).
