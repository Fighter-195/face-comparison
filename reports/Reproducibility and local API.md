## 10. Reproduce the benchmark and run the local API

The repository's main branch contains the current study. Earlier project files are in `archive/`.

| Path | Contents |
| --- | --- |
| `current/` | Dataset preparation, scoring, calibration, evaluations, runtime tests and report generation |
| `runs/verification-audit/` | Benchmark tables, scalar score evidence for the final policy, plots, model hashes and recorded measurements |
| `reports/` | Mentor report, detailed benchmark audit and this reproducibility guide |
| `local_api/` and `dist/` | Source setup and downloadable Windows ZIP for the FaceTransformer CPU API |
| `archive/` | Original project and historical benchmark files |

### Replay the final numbers from a clean checkout

With Python 3.11 available, run the following command in the repository root. It needs only the Python standard library and the committed scalar evidence. It calibrates aligned and fallback routes from the calibration rows, applies the frozen thresholds to the test rows and checks all four confusion counts by route against the verified exports. It should print 842/914 (92.12%) for CALFW and 836/874 (95.65%) for XQLFW.

```powershell
py -3.11 current/replay_final.py
```

This replay starts from saved scores and split assignments. Use the full benchmark workspace to audit identity membership or rerun model inference from the images. Retrieve CALFW and XQLFW from their original sources, prepare their pair lists and images, and restore the checkpoints listed by SHA-256 in the checkpoint manifest. The detailed benchmark audit records the dataset formats, runtime versions, caches and preparation commands. Set up the benchmark environment and run the following modes from the root.

```powershell
& '.\Run Benchmark.cmd' verify
& '.\Run Benchmark.cmd' scores
& '.\Run Benchmark.cmd' face-transformer
& '.\Run Benchmark.cmd' latency
```

`verify` checks the recorded evidence. `scores` fills missing encoder caches and regenerates the original comparison. `face-transformer` runs or reuses final-model caches and measures sequential CPU processing. `latency` refreshes timing on the host and exercises the earlier IR-101 API. The full workspace uses benchmark photos, pre-trained weights and private local caches omitted from the public release. Timing values depend on hardware and load.

### Start the final FaceTransformer API on Windows

Install 64-bit Python 3.11 with the Windows launcher. Extract `dist/face-transformer-local-api.zip` or open the source folder `local_api/`. Open PowerShell in that folder, then run the following.

```powershell
 .\Setup.cmd
 .\Start.cmd
```

Setup installs the pinned CPU dependencies and fetches hash-verified checkpoints from their original publishers. The server can then run offline. Open the [local upload page](http://127.0.0.1:8000/), select two photos and read the verdict, route, similarity and cutoff. The API exposes `GET /health`, `GET /usage`, `GET /docs` and `POST /compare`. The compare endpoint accepts multipart fields `image_a` and `image_b`. Stop the server with Ctrl+C.

The package uses the XQLFW settings associated with the 836/874 result. The historical HTTP concurrency plot in this report measures the earlier AdaFace IR-101 and FaceNet API. [Repository and current source](https://github.com/Fighter-195/face-comparison) · [Local API instructions](../local_api/README.md)

### Refresh final CPU processing and concurrency results

Use the installed API Python environment and point `--model-dir` at the folder populated by package setup. The fixture sampler also needs the XQLFW image dataset and the verified FaceTransformer vector cache. The runner starts one process, then two independent replicas, and sends real HTTP uploads to loopback.

```powershell
.\local_api\.venv\Scripts\python.exe .\current\benchmark_face_transformer_api.py --model-dir .\local_api\models
& '.\.venv-cuda\Scripts\python.exe' .\current\benchmark_legacy_cascades.py
& '.\.venv-cuda\Scripts\python.exe' .\current\benchmark_legacy_cascades.py --review
& '.\.venv-cuda\Scripts\python.exe' .\current\build_mentor_pdf.py
```

The legacy scripts use saved paired evidence for both datasets to verify sampled live routes and verdicts. Run the timing jobs sequentially. Process CPU time counts model-worker threads. Elapsed processing and HTTP latency also reflect scheduler contention and the input mix.
### Repeat the matched API comparison

The benchmark runs the release ZIPs against the same image bytes and saves per-request timings. Use the prepared workspace with CALFW and XQLFW images, the landmark cache, and the benchmark environments. The original API ZIP is also kept under `archive/local-api/` in the release checkout. Restore the original encoder files under `models/` from their authorized sources.

```powershell
& '.\.venv-cuda\Scripts\python.exe' current/benchmark_matched_apis.py --legacy-python '.venv-cuda/Scripts/python.exe' --final-python 'local_api/.venv/Scripts/python.exe' --final-models 'local_api/models'
```

Run `local_api\Setup.cmd` before this command to create the final package environment and its model directory. The released timings were collected using PyTorch 2.11.0+cu128 on CPU and OpenCV 4.13.0 for the legacy API, and OpenVINO 2025.4.1 and OpenCV 4.11.0 for FaceTransformer. Use the same versions and inputs when comparing against the archived run.
