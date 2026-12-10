# FaceTransformer local comparison

This Windows CPU app runs the XQLFW FaceTransformer policy with landmark retry and center-crop fallback. The fixed aligned and fallback cosine cutoffs are `0.7791965007781982` and `0.6983886957168579`. The results in the mentor report describe public benchmark pairs. A fallback uses a center crop when landmarks remain unavailable, so it can include multiple faces or background. The independent check produced a fallback match from two identical blank images.

1. Install 64-bit Python 3.11 with the Windows launcher.
2. Extract the app ZIP, or open this folder from the source checkout.
3. Run `Setup.cmd`. It creates a virtual environment and downloads seven hash-verified model files into `models`. The first setup requires internet access and approximately 310 MB for model files plus the Python packages.
4. Run `Start.cmd` and open [the upload page](http://127.0.0.1:8000/). Use `Start.cmd --port 8001` if port 8000 is occupied.

After setup, the server runs offline on loopback. An existing verified model directory can be selected with the `FACE_TRANSFORMER_MODELS` environment variable.

Use `GET /health` for the active cutoffs and `GET /usage` for startup and memory measurements. For comparison, send `POST /compare` with multipart fields `image_a` and `image_b`.

```powershell
curl.exe -F "image_a=@C:\photos\first.jpg" -F "image_b=@C:\photos\second.jpg" http://127.0.0.1:8000/compare
```

The response gives the verdict, route, cosine similarity and cutoff. `processing_ms` measures the elapsed time for file read, decode, alignment, inference and decision. `process_cpu_ms` measures CPU consumed by this worker's threads during processing. `queue_ms` is the wait after multipart parsing and before processing starts. Client round-trip time also includes upload and response. `/usage` returns cumulative process CPU seconds and memory for the process serving that port.

## Concurrent comparisons

Each API process runs one comparison at a time and admits up to eight comparisons, including the active one. Beyond that limit, the service returns HTTP 503 with `Retry-After: 1`. Clients can retry after the indicated wait. Lower the limit with `Start.cmd --max-pending 4` to cap wait times sooner.

To run two independent model processes, keep the first terminal open and start `Start.cmd --port 8001` in a second terminal. Both listen on loopback. A caller or gateway can alternate requests between the two ports. Each process holds a copy of the model. Measure client p95, accepted/attempted requests, and completed comparisons per second before increasing the replica count.

Models come from [the FaceTransformer release](https://huggingface.co/Martlgap/FaceTransformerOctupletLoss), [OpenCV Zoo](https://github.com/opencv/opencv_zoo) and [Intel Open Model Zoo](https://github.com/openvinotoolkit/open_model_zoo).
