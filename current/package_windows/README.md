# Local face comparison for Windows

This package contains the CPU-only API, browser upload page, and calibrated cutoffs. It needs 64-bit Python 3.11 with the Windows Python launcher. Setup needs internet access to install dependencies. Comparisons run locally and work offline after setup.

## Run the package

1. Extract the ZIP and open PowerShell in the extracted folder.
2. Run `.\Setup.cmd` once.
3. Extract `face-comparison-model-weights.zip` into the app folder so its `models` directory sits beside `current`. You can also point `FACE_COMPARE_MODEL_DIR` to an existing models directory with the same layout.

   ```text
   models/
     face_detection_yunet_2023mar.onnx
     face_recognition_sface_2021dec.onnx
     comparison/
       AdaFace-IR101-WebFace4M.safetensors
       20180402-114759-vggface2.pt
   ```

4. Run `.\Start.cmd`. Wait for `Application startup complete`, then open [the upload page](http://127.0.0.1:8000/). Use Ctrl+C in PowerShell to stop the server. If another app uses port 8000, run `.\Start.cmd --port 8001` and open [port 8001](http://127.0.0.1:8001/).

The four model files are supplied separately. The AdaFace pretrained weights require an MSU license for commercial use. The AdaFace license is included at `models/comparison/AdaFace/LICENSE`. [AdaFace project](https://github.com/mk-minchul/AdaFace)

If you already have a compatible local Python environment, you can set `FACE_COMPARE_PYTHON` to the absolute path to its `python.exe` and launch with `.\Start.cmd`.

## Send a request

`GET /health` returns `{"status":"ready"}` once the models have loaded. To compare two images, send a multipart `POST /compare` with `image_a` and `image_b`. Each upload can be up to 12 MiB and 30 megapixels.

```powershell
curl.exe -F "image_a=@C:\photos\first.jpg" -F "image_b=@C:\photos\second.jpg" http://127.0.0.1:8000/compare
```

```json
{
  "similarity_score": 0.716053,
  "cutoff_score": 0.227061465382576,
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

## Inspect timings and resource usage

The upload page displays processing time and server CPU time for the last comparison. Processing includes image decoding and inference. Model preload is measured at startup, outside the comparison. The API also returns average CPU usage and process memory in the comparison response. A CPU value of 100% represents one logical core. Open the [usage endpoint](http://127.0.0.1:8000/usage) for current memory and startup measurements.

## Face comparison pipeline

1. The server decodes both uploads in color and runs YuNet face detection.
2. When each image has exactly one detected face, SFace aligns both faces using facial landmarks and AdaFace IR-101 (WebFace4M) generates the embeddings.
3. When either image has zero or multiple detections, FaceNet (VGGFace2) generates embeddings from center crops of both original images.

| Scoring model | CALFW cutoff |
| --- | ---: |
| AdaFace IR-101 | 0.227061465382576 |
| FaceNet | 0.3881542682647705 |

The server computes cosine similarity from the two embeddings. A score at or above the applicable cutoff yields `SAME_PERSON`. A lower score yields `DIFFERENT_PERSON`. The historical CALFW pair-fold evaluation got 5,714 of 6,000 pairs correct (95.23%) using cutoffs recalibrated on the other nine folds. The fixed app cutoffs above were calibrated on all 6,000 CALFW pairs.
