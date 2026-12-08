# Face comparison: models and timings

## Interactive use (preload once)

From the project root, start the runner without image paths. It loads the
models once, then prompts for as many image pairs as needed. Enter `q` to quit.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py current\compare_two_images.py --device cpu
```

For CUDA, use the CUDA environment:

```powershell
$py = '.\.venv-cuda\Scripts\python.exe'
& $py current\compare_two_images.py --device cuda
```

At each prompt, paste a full image path. Paths with spaces are accepted; quote
characters around a pasted path are stripped.

To compare just one pair without entering interactive mode, provide both paths:

```powershell
& $py current\compare_two_images.py "C:\path\to\image1.jpg" "C:\path\to\image2.jpg" --device cuda
```

## Pipeline

1. YuNet detects faces. SFace's `alignCrop` aligns a detected face; SFace does
   not produce the comparison similarity.
2. With exactly one detected face in both images, AdaFaceIR101 produces the
   cosine similarity and makes the decision.
3. If YuNet does not find exactly one face in both images, FaceNet compares
   center-cropped raw images instead.

## Timing output

The initial `PRELOAD SUMMARY` reports each model's loading and warm-up time,
calibration and metadata reading, and total preload duration. Interactive
comparisons reuse these loaded models; their `model_load_by_model` timings are
therefore zero. Each pair prints the result, decision model, similarity score
and other available model scores, decision cutoff, end-to-end time, per-model
load/inference times, and detection/alignment times. The single-pair command
loads models on demand, so its per-model load times are nonzero. End-to-end
pair timing excludes the initial preload and time spent at the prompts.

All model file sizes below are on-disk checkpoint sizes. The two PyTorch
parameter counts are learnable parameter tensors in the corresponding
architectures; YuNet and SFace parameter counts are not exposed through the
OpenCV APIs used here.

## Model inventory

| Model | Role and architecture | Input / embedding | Parameters | Weight file | On-disk size |
|---|---|---|---:|---|---:|
| AdaFaceIR101 | AdaFace, IR-101 backbone; WebFace4M checkpoint | 112 x 112 BGR / 512-D | 65,150,912 | `models/comparison/AdaFace-IR101-WebFace4M.safetensors` | 260,980,552 bytes (248.89 MiB) |
| FaceNet | InceptionResnetV1; VGGFace2 checkpoint | 160 x 160 RGB / 512-D | 23,482,624 | `models/comparison/20180402-114759-vggface2.pt` | 111,898,327 bytes (106.71 MiB) |
| YuNet | OpenCV `FaceDetectorYN`, March 2023 ONNX | Original image dimensions / face boxes, landmarks, detection confidence | Not exposed by OpenCV API | `models/face_detection_yunet_2023mar.onnx` | 232,589 bytes (0.22 MiB) |
| SFace aligner | OpenCV `FaceRecognizerSF`, used for `alignCrop` only | Detected face and landmarks / aligned crop | Not exposed by OpenCV API | `models/face_recognition_sface_2021dec.onnx` | 38,696,353 bytes (36.90 MiB) |

AdaFaceIR101 uses BGR preprocessing. The FaceNet fallback center-crops each
original image before resizing and embedding. The calibration folder contains
older EdgeFace scores, but this comparator neither runs EdgeFace nor uses its
scores.

## Similarity scores

The runner reports cosine similarity scores only; it does not calculate or
display probabilities. The decision cutoff is derived from the saved CALFW
score files. The printed result is `SAME_PERSON` or `DIFFERENT_PERSON` based
on the selected model's score and cutoff.

## Test grayscale with AdaFaceIR101 only

This experiment reuses the saved YuNet/SFace aligned crops, converts each crop
to grayscale, replicates it into three channels, and runs only AdaFaceIR101.
Detection and alignment stay unchanged so the comparison isolates the
recognizer's grayscale input effect.

```powershell
$py = '.\.venv-cuda\Scripts\python.exe'
& $py current\test_models.py --device cuda --prepared runs\CALFW-fresh --out runs\CALFW-grayscale-cuda --models AdaFaceIR101 --grayscale
& $py current\compare_grayscale.py --color runs\CALFW-ir101-edgeface-fallback-cuda --grayscale runs\CALFW-grayscale-cuda
```

The comparison reports color-versus-grayscale score means and 10-fold
cross-validated accuracy on the same scored pairs. It writes the summary to
`runs\CALFW-grayscale-cuda\grayscale-comparison.csv`.

To evaluate the grayscale recognition pipeline, also score EdgeFace on the
detected crops and FaceNet on the grayscale raw-image fallback, then compare
the four recognizer routes using the same ten-fold CALFW protocol:

```powershell
$py = '.\.venv-cuda\Scripts\python.exe'
$out = 'runs/CALFW-grayscale-pipeline-cuda'
& $py current\test_models.py --device cuda --prepared runs\CALFW-fresh --out $out --models AdaFaceIR101 EdgeFace --grayscale
& $py current\test_models.py --device cuda --mode raw --out $out --models FaceNet --grayscale
& $py current\compare_fallback.py $out --primary AdaFaceIR101 --review EdgeFace --review-width 0.02
```

YuNet detection and SFace alignment use the existing color-prepared crops in
both variants; grayscale is applied to recognizer inputs to isolate the effect
on recognition scores.
