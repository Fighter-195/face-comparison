# Local face comparison API

## Build or use the Windows package

Run `py -3.11 current\build_local_api_package.py` from the project root to build
`dist\face-comparison-local-api.zip`. The ZIP contains the API, UI, dependency
list, calibrated cutoffs, and a setup and start script. Follow the
[package instructions](package_windows/README.md) to supply the model weights
and launch it. You can point the package to an existing models directory by
setting `FACE_COMPARE_MODEL_DIR` to its absolute path.

## Start the CPU-only server

From the project root in PowerShell:

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r current\local_api_requirements.txt
& $py current\local_api.py
```

Wait for `Application startup complete` in the terminal, then open
`http://127.0.0.1:8000/`. Select two photos and press **Compare photos**.
The address `/compare` is an upload endpoint, not a page to open directly.

The comparison response contains the three score and verdict fields and a
`metrics` object. For example:

```json
{
  "similarity_score": 0.716053,
  "cutoff_score": 0.227061,
  "verdict": "SAME_PERSON",
  "metrics": {
    "model": "AdaFaceIR101",
    "processing_time_ms": 420.0,
    "process_cpu_time_ms": 900.0,
    "process_cpu_percent": 214.3,
    "process_rss_mib": 1000.0
  }
}
```

The score and cutoff belong to AdaFaceIR101 when both images have exactly one
detected face. If either image does not, they belong to the FaceNet fallback.
The API uses the saved CALFW cutoffs of 0.227061465382576 for AdaFaceIR101 and
0.3881542682647705 for FaceNet.
The API accepts images up to 12 MiB each and 30 megapixels.

`GET /usage` reports current, startup, and peak process memory where available,
preload time, and CPU thread settings. See the [main README](../README.md) for
metric definitions.

The server binds to `127.0.0.1`, so it is only reachable from this computer.
It does not save uploaded images as application files. Stop it with Ctrl+C in
the terminal.

If the page reports `ERR_CONNECTION_REFUSED`, the server is not running or did
not finish startup. Check the server terminal for startup errors.

## Model-weight license

The included AdaFace license says its pretrained models are free for
non-commercial research; commercial use requires a license from Michigan State
University. Confirm permission before distributing the AdaFace checkpoint or
using it for company/business purposes.
