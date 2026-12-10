# Local face comparison for Windows

Compare two photos on your own computer. The CPU-only app includes a browser upload page, an HTTP API, and local measurements for processing time, CPU, and memory. It uses AdaFace IR-101 (WebFace4M) as the primary model and FaceNet (VGGFace2) as the fallback.

[Word setup guide](reports/Local%20Face%20Comparison%20-%20Setup%20and%20API%20Guide.docx)

## 1. Get the two ZIPs

- [face-comparison-local-api.zip](dist/face-comparison-local-api.zip) contains the API, upload page, calibrated cutoffs, and Windows setup and launch scripts.
- [face-comparison-model-weights.zip](dist/face-comparison-model-weights.zip) contains the four original model files. Keep this archive separate from the app ZIP and extract both as described below.

Install 64-bit Python 3.11 with the Windows Python Launcher. Open PowerShell and run `py -3.11-64 --version` to check. You need internet access for the one-time dependency install. After that, comparisons run offline without a GPU or an API key. [Python downloads for Windows](https://www.python.org/downloads/windows/)

If you prefer to clone the branch, install Git LFS and run the commands below. GitHub's generated **Download ZIP** can deliver a small pointer in place of the weights ZIP. Cloning with Git LFS retrieves the actual archive. [Git LFS documentation](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage)

```powershell
git lfs install
git clone --branch local-api-package https://github.com/Fighter-195/face-comparison.git
Set-Location .\face-comparison
git lfs pull --include="dist/face-comparison-model-weights.zip"
Set-Location .\dist
```

## 2. Extract and install

Open PowerShell in the folder containing the two ZIPs, such as your Downloads folder or the repository's `dist` folder. These commands use a new folder under your user profile. On a retry, either use a new folder name or skip steps that already completed.

```powershell
$installDir = Join-Path $env:LOCALAPPDATA 'FaceComparison'
Expand-Archive .\face-comparison-local-api.zip -DestinationPath $installDir
$appDir = Join-Path $installDir 'face-comparison-local-api'
Expand-Archive .\face-comparison-model-weights.zip -DestinationPath $appDir
Set-Location -LiteralPath $appDir
.\Setup.cmd
```

Check for `Setup complete`. The extracted folder should have this layout.

```text
face-comparison-local-api/
  Setup.cmd
  Start.cmd
  current/
  models/
    face_detection_yunet_2023mar.onnx
    face_recognition_sface_2021dec.onnx
    comparison/
      AdaFace-IR101-WebFace4M.safetensors
      20180402-114759-vggface2.pt
```

If the four model files are already installed in the same layout, you can skip extracting the weights ZIP and set `FACE_COMPARE_MODEL_DIR` to the absolute path of that `models` directory. The AdaFace pretrained weights require a Michigan State University license for commercial use. [AdaFace license](https://github.com/mk-minchul/AdaFace/blob/master/LICENSE)

## 3. Start the server and compare photos

From the extracted `face-comparison-local-api` folder, run `.\Start.cmd` and wait for `Application startup complete`. Keep that PowerShell window open while using the app. Press **Ctrl+C** in that window to stop the server.

Open the [local upload page](http://127.0.0.1:8000/). Select two image files and click **Compare photos**. The page displays the scores, verdict, scoring model, processing time, and server CPU time. Use a clear photo with one visible face in each file to exercise the primary model.

## 4. Call the API from another program

In a second PowerShell window, ask the server whether it is ready.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Send `POST /compare` as multipart form data using the fields `image_a` and `image_b`. Substitute the paths to your own photos.

```powershell
curl.exe -F "image_a=@C:\photos\first.jpg" `
  -F "image_b=@C:\photos\second.jpg" `
  http://127.0.0.1:8000/compare
```

A successful response returns `similarity_score`, `cutoff_score`, `verdict`, and a `metrics` object. Read the live server snapshot with `Invoke-RestMethod http://127.0.0.1:8000/usage`.

The server listens on `127.0.0.1`. Each image can be up to 12 MiB and 30 megapixels.

## 5. Read the measurements

| Measurement | What it measures |
| --- | --- |
| Processing time | Server wall-clock time to read and decode the uploaded images, detect and align faces, run inference, and produce the verdict. Excludes startup model loading, request upload, and sending the response. |
| Server CPU time and average CPU | CPU time consumed by the server process during processing. Average CPU divides CPU time by elapsed processing time. On this scale, 100% means one logical core, so multithreaded work can exceed 100%. |
| Server memory (RSS) | Physical memory currently resident for the whole server process. The comparison API reports memory after processing. The usage endpoint reports memory before preload, at readiness, and when requested. On Windows it also reports the peak since startup. |
| Weight size and preload time | Total size of the four model files on disk and time spent loading and warming the pipeline at startup. |

RSS includes Python, the model runtime, model weights, and buffers. For an estimate of the memory added by loading and warming models, compare the before-preload and ready RSS snapshots. The weights on disk total about 393 MiB before compression.

## Face comparison pipeline

1. The server decodes both uploaded images in color and runs YuNet face detection on each.
2. If YuNet finds exactly one face in each image, SFace aligns the faces using facial landmarks. AdaFace IR-101 (WebFace4M) turns the two aligned crops into embeddings. This path uses a cutoff of `0.227061465382576`.
3. If either image has zero or multiple detections, FaceNet (VGGFace2) embeds center crops of both original images. This path uses a cutoff of `0.3881542682647705`.

The server computes cosine similarity from the two embeddings. A score at or above the selected cutoff yields `SAME_PERSON`. A lower score yields `DIFFERENT_PERSON`. The historical CALFW pair-fold evaluation got 5,714 of 6,000 pairs correct (95.23%) using cutoffs recalibrated on the other nine folds. The fixed app cutoffs above were calibrated on all 6,000 CALFW pairs.

## Troubleshooting

| What you see | What to do |
| --- | --- |
| Python launcher unavailable | Install 64-bit Python 3.11 with the Windows Python Launcher. Open a new PowerShell window and rerun the version check. |
| Setup reports package download errors | Check access to PyPI and the PyTorch CPU wheel index, then rerun `Setup.cmd`. |
| Missing model weights | Check the file paths above. Extract the weights ZIP into the extracted app folder so the archive's `models` folder sits beside `current`. |
| Weights ZIP is very small or fails to open | Fetch the archive via Git LFS with the clone instructions above. The full archive is hundreds of megabytes. |
| `ERR_CONNECTION_REFUSED` | Keep `Start.cmd` running and wait for startup. If it exits, check the terminal error. |
| Port 8000 already in use | Run `.\Start.cmd --port 8001` and use port 8001 in the browser and API commands. |
| HTTP 400, 413 or 422 | For 400, use valid, nonempty image files. For 413, use smaller images. For 422, include both multipart field names exactly as shown. |

## Run or rebuild from the source checkout

From the repository root in PowerShell, run:

```powershell
py -3.11-64 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r .\current\local_api_requirements.txt
Expand-Archive .\dist\face-comparison-model-weights.zip -DestinationPath .
& $py .\current\local_api.py
```

If the weights are already in `models`, skip the extraction step. With Python installed, rebuild the app ZIP from the repository root by running `py -3.11-64 current\build_local_api_package.py`. The builder writes `dist\face-comparison-local-api.zip`; the weights archive stays separate.

Historical workflows use additional local data, scores, or tools. The two ZIPs are sufficient for the current app. [CALFW experiment guide](current/README.md) · [Model and comparator guide](current/MODEL_AND_RUN_GUIDE.md) · [Original prototype guide](https://github.com/Fighter-195/face-comparison/blob/main/Face_comparision/README.md)

## Reproduce the mentor benchmark

Use the prepared Windows project folder with Python 3.11 in `.venv-cuda`, the CALFW and
XQLFW datasets, the pinned model weights under `models`, and the existing audit artifacts
under `runs/verification-audit`. The app ZIP is a smaller runtime package. Use the project
workspace for benchmark commands.

From PowerShell in the project root:

```powershell
& '.\Run Benchmark.cmd'
```

The default verifies the recorded checkpoint hashes, recomputes published-fold and
held-out results from pair evidence, and regenerates
[the mentor report](reports/Face%20verification%20project%20and%20benchmark.md).

| Mode | Command | What it does |
| --- | --- | --- |
| Verify | `& '.\Run Benchmark.cmd' verify` | Replay the saved evidence and refresh the report |
| Scores | `& '.\Run Benchmark.cmd' scores` | Fill missing embedding caches, regenerate verification metrics, and redraw score plots |
| FaceTransformer | `& '.\Run Benchmark.cmd' face-transformer` | Run or reuse the fixed FaceTransformer configurations on both datasets and measure sequential CPU latency on XQLFW |
| Latency | `& '.\Run Benchmark.cmd' latency` | Refresh CPU component profiles, preprocessing timing and localhost API bursts |

Scores mode uses prepared reference crops in `runs/CALFW-fresh` and `runs/XQLFW-fresh`.
The integrity replay uses independently rebuilt detection manifests in
`runs/verification-audit/prepare-CALFW` and `prepare-XQLFW`. FaceTransformer mode
uses its pinned ONNX file, Intel detector and landmark files, and isolated OpenVINO
and MediaPipe runtimes already present in the audit folder. Latency mode refreshes
timing CSVs on the current hardware. All modes write generated evidence under
`runs/verification-audit`. The detailed audit report documents dataset preparation
and the measured runtime setup.

Use `& '.\Run Benchmark.cmd' --help` to list the modes.
