# Run CALFW

Open the EY intern genai folder in VS Code and open Terminal → New Terminal. The Python environment, model weights, labels, and raw photos are already in this folder.

Run these commands from the project root. YuNet creates face crops once. The next two commands score the detected faces and the center crops, respectively. Each runs all five recognizers.

```powershell
$py = '.\.venv\Scripts\python.exe'
$run = 'runs/CALFW-fresh'
& $py current/prepare_faces.py --out $run
& $py current/test_models.py --out $run --models SFace FaceNet AdaFace EdgeFace AuraFace
& $py current/test_models.py --out $run --mode raw --models SFace FaceNet AdaFace EdgeFace AuraFace
& $py current/evaluate_scores.py $run
& $py current/compare_cascade.py $run
& $py current/compare_fallback.py $run
& $py current/compare_detector.py runs --exclude CALFW CALFW-saved
```isn

For keyboard runs, open Run and Debug with Ctrl+Shift+D, select the matching CALFW entry, and press F5 or Ctrl+F5. Work through entries 1 to 7. Entry 0 re-extracts the raw photos from the local archive if needed. The recognizer adapters are imported by the scoring script.

See [saved benchmark results](results/CALFW) for the scores used in the report. Open the [reports folder](../reports) for the Word report and study guide.

The existing **Prototype - Compare two photos** Run and Debug entry is a legacy demo; use the current comparator below for the AdaFaceIR101, YuNet, and FaceNet pipeline. The run menu also has entries for the supporting AFW, LFW, and CFP scripts.

## Run CALFW scoring on CUDA

If `.venv-cuda` is already set up, use the scoring commands below. For a new
setup, run these commands from the project root in PowerShell. The installs
require access to the PyTorch and PyPI package indexes.

```powershell
$cpu = '.\.venv\Scripts\python.exe'
if (-not (Test-Path '.\.venv-cuda\Scripts\python.exe')) {
    & $cpu -m venv .venv-cuda
}
$gpu = '.\.venv-cuda\Scripts\python.exe'
& $gpu -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
& $gpu -m pip install opencv-python numpy timm safetensors onnxruntime Pillow requests tqdm
& $gpu -m pip install --no-deps facenet-pytorch==2.6.0
& $gpu -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name()); print(torch.ones(1, device='cuda').item())"
```

The FaceNet package declares older PyTorch and torchvision versions. Installing
it with `--no-deps` keeps the CUDA build selected above and uses the same FaceNet
package version as the CPU environment.

```powershell
$gpu = '.\.venv-cuda\Scripts\python.exe'
& $gpu current/test_models.py --device cuda --models EdgeFace AdaFace FaceNet
& $gpu current/test_models.py --device cuda --models EdgeFace AdaFace FaceNet --mode raw
& $gpu current/evaluate_scores.py runs/CALFW-cuda
```

CUDA scoring reads the prepared crops in `runs/CALFW-fresh` and writes scores
to `runs/CALFW-cuda` by default. Use `--prepared` for a different crop folder
and `--out` for a different score folder. FaceNet, AdaFace (including IR-101),
and EdgeFace run their neural networks on the GPU. YuNet, SFace, AuraFace,
image preparation, and cosine scores use the CPU. The terminal prints the
device used by each recognizer. Batch size defaults to 32 and can be set with
`--batch-size`. In VS Code, select **CALFW CUDA - Score detected faces** in
Run and Debug. The existing commands default to CPU.

## Time EdgeFace on CPU and CUDA

Run from the project root. The timing script uses the existing crops and manifest in
`runs/CALFW-fresh`. Pass `--crops-run` to use a different crop folder. Both
devices receive the same ordered set of crops. Use a fresh `--out` directory for
each comparison.

```powershell
$cpu = '.\.venv\Scripts\python.exe'
$run = 'runs/EdgeFace-timing'
& $cpu current/benchmark_edgeface.py --devices cpu --out $run
```

Once the CUDA environment above is ready, time the same crop set using the same
output folder as the CPU timing run.

```powershell
$gpu = '.\.venv-cuda\Scripts\python.exe'
& $gpu current/benchmark_edgeface.py --devices cuda --out $run
```

The default run uses 1,024 crops, three timed passes per setting, and batches of
32, 64, 128, and 256. Each setting runs with and without a background thread
that reads and prepares the next batch. The median includes reading crops,
resizing and normalizing them, running EdgeFace, and bringing its output back
to CPU memory. Model loading, warm-up, face detection, and pair scoring are
outside the timer. The CSV records throughput and the PyTorch version, along
with peak allocated GPU memory for CUDA. The local reference file holds the
first run's embeddings so the script can report numerical differences.

In VS Code, select `.venv` or `.venv-cuda` as the interpreter and run the same
command in the terminal. To compare CPU and CUDA using the same PyTorch build,
run the timing script with `.venv-cuda`, omit `--devices`, and choose a new
output directory. Use `--images 6000` for a larger crop sample or a value above
the number of available crops to time all of them. Image counts and pair counts
are separate.

## AdaFace IR-101 on prepared CALFW crops

The runner reads the prepared crops in `runs/CALFW-fresh`. IR-101 is slower
on CPU than the default IR-18 model. The CUDA run writes scores to
`runs/CALFW-ir101-cuda` and prints progress while it processes the images.

```powershell
$py = '.\.venv-cuda\Scripts\python.exe'
& $py current/test_models.py --device cuda --prepared runs/CALFW-fresh --out runs/CALFW-ir101-cuda --models AdaFaceIR101
if ($LASTEXITCODE -eq 0) {
    & $py current/evaluate_scores.py runs/CALFW-ir101-cuda
}
```

For CPU scoring in VS Code, choose **IR-101 1 - Score prepared CALFW crops**,
then **IR-101 2 - Evaluate CALFW scores**. Those profiles use
`runs/CALFW-ir101`. Both paths use the standard accuracy-based cutoff calibration.

## Compare individual images

From the project root, start the interactive runner without image paths. It
preloads the models once, prints preload and warm-up timings, and then prompts
for image pairs. Enter `q` to quit.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py current\compare_two_images.py --device cpu
```

For CUDA, use `.venv-cuda\Scripts\python.exe` and `--device cuda`. To run only
one pair without the prompts, provide both image paths. Output includes each
model's cosine score, the result and cutoff, end-to-end time, and per-model
load/inference timings. The runner reports similarity scores only; it does not
calculate probabilities. See [the model guide](MODEL_AND_RUN_GUIDE.md) for
model details and timing definitions.

## Local CPU API

Start the local upload UI and API with:

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py current\local_api.py
```

After startup completes, open `http://127.0.0.1:8000/` and select two photos.
The page shows the similarity score, cutoff, verdict, scoring model, processing
time, and server CPU time. See the [API test guide](LOCAL_API_GUIDE.md) for setup
and usage details.
