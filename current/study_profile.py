"""Profile each face encoder in a fresh CPU process on the same image pairs."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from time import perf_counter, process_time

import cv2
import numpy as np
import psutil
import torch

import compare_two_images as comparator
from dataset import image_paths, read_pairs, write_csv
from test_models import CUDA_MODELS
from study_embeddings import OUT, STUDY_MODELS
from study_queue import measure_bursts


ROOT = Path(__file__).resolve().parents[1]

FILES = {
    "SFace": "face_recognition_sface_2021dec.onnx",
    "FaceNet": "comparison/20180402-114759-vggface2.pt",
    "AdaFace": "comparison/AdaFace-IR18-WebFace4M.safetensors",
    "AdaFaceIR101": "comparison/AdaFace-IR101-WebFace4M.safetensors",
    "EdgeFace": "comparison/edgeface_xs_gamma_06.pt",
    "AuraFace": "comparison/AuraFace-v1.onnx",
    "YuNet": "face_detection_yunet_2023mar.onnx",
}
if "ArcFace" in STUDY_MODELS:
    FILES["ArcFace"] = "comparison/ArcFace-R50-buffalo_l.onnx"
MIB = 1024**2


def onnx_counts(path):
    sys.path.insert(0, str(ROOT / "runs/verification-study/deps"))
    try:
        import onnx
    finally:
        sys.path.pop(0)
    graph = onnx.load(path, load_external_data=False).graph
    return sum(int(np.prod(tensor.dims)) for tensor in graph.initializer
               if tensor.data_type in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.DOUBLE))


def fixtures(fallback=False):
    dataset = ROOT / "datasets" / "CALFW"
    pairs = read_pairs(dataset)
    paths = image_paths(dataset, ROOT / "runs/CALFW-fresh", "detected", pairs)
    eligible = [p for p in pairs if (p["image_a"] in paths and p["image_b"] in paths) != fallback]
    choices = np.random.default_rng(52).choice(len(eligible), 24, replace=False)
    return [(dataset/"raw"/eligible[i]["image_a"], dataset/"raw"/eligible[i]["image_b"]) for i in choices]


FALLBACK_ROUTE = "AdaFaceIR101 with FaceNet fallback route"
REVIEW_ROUTE = "AdaFaceIR101 with EdgeFace review route"
AURA_REVIEW_ROUTE = "AuraFace with SFace review route"
PROFILE_MODELS = (*STUDY_MODELS, "YuNet", FALLBACK_ROUTE, REVIEW_ROUTE, AURA_REVIEW_ROUTE)
PROFILE_ROUTES = {
    FALLBACK_ROUTE: ("AdaFaceIR101", "FaceNet", True),
    REVIEW_ROUTE: ("AdaFaceIR101", "EdgeFace", False),
    AURA_REVIEW_ROUTE: ("AuraFace", "SFace", False),
    "ArcFace with EdgeFace review route": ("ArcFace", "EdgeFace", False),
    "ArcFace with IR-101 fusion route": ("ArcFace", "AdaFaceIR101", False),
    "ArcFace with FaceNet fallback route": ("ArcFace", "FaceNet", True),
}
if "ArcFace" in STUDY_MODELS:
    PROFILE_MODELS += tuple(route for route in PROFILE_ROUTES if route.startswith("ArcFace"))


def profile(name, queue_rows):
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model_dir = ROOT / "models"
    route = name
    name, route_secondary, use_fallback = PROFILE_ROUTES.get(route, (route, None, False))
    model_path = model_dir / FILES[name]
    secondary_adapter = import_module(f"recognizers.{route_secondary.lower()}") if route_secondary else None
    adapter = import_module(f"recognizers.{name.lower()}") if name != "YuNet" else None
    detector, aligner = comparator.load_opencv_models()[0] if name != "YuNet" else (None, None)
    process = psutil.Process()
    before = process.memory_info().rss
    begin = perf_counter()
    if adapter is None:
        detector = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), 0.85)
    else:
        embed = adapter.load(model_dir, **({"device": "cpu"} if name in CUDA_MODELS else {}))
    if secondary_adapter is not None:
        secondary_kwargs = {"device": "cpu"} if route_secondary in CUDA_MODELS else {}
        secondary_embed = secondary_adapter.load(model_dir, **secondary_kwargs)
    load_ms = (perf_counter() - begin) * 1000
    loaded = process.memory_info().rss

    def run_pair(pair):
        began = perf_counter()
        cpu_start = process_time()
        images = [cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) for data in pair]
        if any(image is None for image in images):
            raise ValueError("Unreadable profiling JPEG")
        decoded = perf_counter()
        if adapter is None:
            for image in images:
                detector.setInputSize((image.shape[1], image.shape[0]))
                detector.detect(image)
            infer_start = decoded
        else:
            crops = [comparator.detect_and_align(image, detector, aligner)[0] for image in images]
            infer_start = perf_counter()
            if use_fallback:
                if all(crop is not None for crop in crops):
                    raise ValueError("Fallback profiling requires a rejected detection")
                comparator.score_images(secondary_embed, *map(comparator.center_crop, images), "FaceNet", "cpu")
            else:
                if any(crop is None for crop in crops):
                    raise ValueError("Selected profiling input failed detection")
                comparator.score_images(embed, *crops, name, "cpu")
                if route_secondary is not None:
                    comparator.score_images(secondary_embed, *crops, route_secondary, "cpu")
        end = perf_counter()
        return [(decoded-began)*1000, (infer_start-decoded)*1000, (end-infer_start)*1000,
                (end-began)*1000, (process_time()-cpu_start)*1000]

    pairs = [tuple(path.read_bytes() for path in pair) for pair in fixtures(fallback=use_fallback)]
    warmup = run_pair(pairs[0])[-2]
    ready = process.memory_info().rss
    times = np.array([run_pair(pair) for pair in pairs])
    memory = process.memory_info()
    cpu_ms = float(times[:,4].mean())
    wall_ms = float(times[:,3].mean())
    if model_path.suffix == ".onnx":
        parameters = onnx_counts(model_path)
        count_kind = "floating-point ONNX initializer elements"
    else:
        network = next(cell.cell_contents for cell in embed.__closure__
                       if isinstance(cell.cell_contents, torch.nn.Module))
        parameters = sum(parameter.numel() for parameter in network.parameters())
        count_kind = "PyTorch network parameters"
    checkpoint_bytes = model_path.stat().st_size
    if secondary_adapter is not None:
        secondary_path = model_dir / FILES[route_secondary]
        if secondary_path.suffix == ".onnx":
            parameters += onnx_counts(secondary_path)
        else:
            secondary_network = next(cell.cell_contents for cell in secondary_embed.__closure__
                                     if isinstance(cell.cell_contents, torch.nn.Module))
            parameters += sum(parameter.numel() for parameter in secondary_network.parameters())
            if model_path.suffix == ".onnx":
                count_kind = "ONNX floating-point initializer elements plus PyTorch parameters"
        checkpoint_bytes += secondary_path.stat().st_size
    bursts = measure_bursts(run_pair, pairs)
    after_bursts = process.memory_info()
    for row in bursts:
        row["model"] = route
        queue_rows.append(row)
    return dict(model=route, parameters=parameters, count_kind=count_kind,
                checkpoint_bytes=checkpoint_bytes, checkpoint_mib=checkpoint_bytes/MIB,
                load_ms=load_ms, first_pair_ms=warmup, decode_p50_ms=float(np.median(times[:,0])),
                detect_align_p50_ms=float(np.median(times[:,1])) if adapter else None,
                encoder_or_detector_p50_ms=float(np.median(times[:,2])),
                encoder_or_detector_p95_ms=float(np.percentile(times[:,2],95)),
                processing_p50_ms=float(np.median(times[:,3])),
                processing_p95_ms=float(np.percentile(times[:,3],95)), cpu_mean_ms=cpu_ms,
                effective_cpu_cores=cpu_ms/wall_ms, host_capacity_pct=100*cpu_ms/wall_ms/os.cpu_count(),
                before_load_rss_mib=before/MIB, after_load_rss_mib=loaded/MIB,
                after_warmup_rss_mib=ready/MIB, benchmark_end_rss_mib=memory.rss/MIB,
                process_peak_rss_mib=getattr(after_bursts,"peak_wset",after_bursts.rss)/MIB,
                timed_pairs=len(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=PROFILE_MODELS)
    args = parser.parse_args()
    if args.model:
        queue_rows = []
        record = profile(args.model, queue_rows)
        print(json.dumps({"profile": record, "queue": queue_rows}))
        return
    results = []
    queue = []
    for model in PROFILE_MODELS:
        print(f"Profiling {model}", flush=True)
        start = perf_counter()
        result = subprocess.check_output([sys.executable, __file__, "--model", model], text=True)
        payload = json.loads(result.strip().splitlines()[-1])
        record = payload["profile"]
        queue.extend(payload["queue"])
        record["profile_process_total_ms"] = (perf_counter()-start)*1000
        results.append(record)
        write_csv(OUT/"cpu_profile.csv", results)
        write_csv(OUT/"queue_profile.csv", queue)
    hardware = dict(os=platform.platform(), processor=os.environ.get("PROCESSOR_IDENTIFIER"),
                    physical_cores=psutil.cpu_count(False), logical_cpus=os.cpu_count(),
                    ram_mib=psutil.virtual_memory().total/MIB, python=platform.python_version(),
                    torch=torch.__version__, opencv=cv2.__version__, torch_threads=4, opencv_threads=2)
    (OUT/"hardware.json").write_text(json.dumps(hardware, indent=2))
    manifest = []
    for model, relative in FILES.items():
        path = ROOT / "models" / relative
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest.append(dict(model=model, checkpoint=relative, bytes=path.stat().st_size, sha256=digest))
    write_csv(OUT / "model_manifest.csv", manifest)


if __name__ == "__main__":
    main()
