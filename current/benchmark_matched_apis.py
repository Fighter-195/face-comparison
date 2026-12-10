"""Time the two released ZIPs using the same previously untimed photo pairs."""

import argparse
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
import socket
from statistics import mean, median
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter, sleep
from zipfile import ZipFile

import numpy as np

from benchmark_face_transformer_api import AUDIT, ROOT, p95, request, test_identity
from benchmark_local_api import multipart_body
from dataset import read_pairs, write_csv


def endpoints(pair):
    return pair["image_a"], pair["image_b"]


def new_pairs(dataset, count):
    folder = ROOT / "datasets" / dataset
    pairs = read_pairs(folder)
    test = [p for p in pairs if all(map(test_identity, endpoints(p)))]
    excluded = [test[i] for i in np.random.default_rng(52).choice(len(test), 64, replace=False)]
    if dataset == "XQLFW":
        excluded.extend(test[i] for i in np.random.default_rng(42).choice(len(test), 48, replace=False))
        with np.load(AUDIT / "XQLFW_face_transformer_vectors_center_retry.npz", allow_pickle=False) as data:
            aligned = set(data["aligned_names"])
        groups = {True: [], False: []}
        for index in np.random.default_rng(52).permutation(len(test)):
            pair = test[index]
            groups[all(name in aligned for name in endpoints(pair))].append(pair)
        excluded.extend([*groups[True][:28], *groups[False][:4]])
    else:
        with (ROOT / "runs/CALFW-fresh/detections.csv").open(encoding="utf-8", newline="") as stream:
            detected = {r["image"] for r in csv.DictReader(stream) if r["status"] == "ok"}
        for aligned_pair in (True, False):
            pool = [p for p in pairs if all(name in detected for name in endpoints(p)) == aligned_pair]
            excluded.extend(pool[i] for i in np.random.default_rng(52).choice(len(pool), 24, replace=False))
    used = {name for pair in excluded for name in endpoints(pair)}
    selected = []
    for index in np.random.default_rng(20261210).permutation(len(test)):
        pair = test[index]
        if used.isdisjoint(endpoints(pair)):
            used.update(endpoints(pair))
            selected.append((dataset, pair["pair_id"], *multipart_body(
                *(folder / "raw" / name for name in endpoints(pair)))))
            if len(selected) == count + 4:
                return selected[:count], selected[count:]
    raise RuntimeError(f"Insufficient previously untimed photos for {dataset}")


@contextmanager
def running_server(python, entry, env, log_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with log_path.open("w", encoding="utf-8") as log:
        server = subprocess.Popen([str(python), str(entry), "--port", str(port)],
                                  cwd=entry.parent, env={**os.environ, **env},
                                  stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = monotonic() + 60
            while monotonic() < deadline and server.poll() is None:
                try:
                    status, health, _ = request(port, "GET", "/health")
                    if status == 200 and health.get("status") == "ready":
                        break
                except OSError:
                    sleep(.2)
            else:
                raise RuntimeError(f"API did not start. See {log_path}")
            yield port
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait(timeout=20)


def compare(port, sample, api):
    dataset, pair_id, boundary, body = sample
    started = perf_counter()
    status, answer, _ = request(port, "POST", "/compare", body, f"multipart/form-data; boundary={boundary}")
    total_ms = (perf_counter() - started) * 1000
    if status != 200:
        raise RuntimeError(f"{api}: {dataset} pair {pair_id} returned HTTP {status}")
    expected = "SAME_PERSON" if answer["similarity_score"] >= answer["cutoff_score"] else "DIFFERENT_PERSON"
    if answer["verdict"] != expected:
        raise ValueError(f"{api}: verdict inconsistent with cutoff for {dataset} pair {pair_id}")
    m = answer["metrics"]
    if api == "AdaFace IR-101 + FaceNet":
        route = {"AdaFaceIR101": "aligned", "FaceNet raw-image fallback": "raw_fallback"}[m["model"]]
        processing, cpu, memory = m["processing_time_ms"], m["process_cpu_time_ms"], m["process_rss_mib"]
    else:
        route = answer["route"]
        processing, cpu, memory = m["processing_ms"], m["process_cpu_ms"], m["rss_mib"]
    return dict(dataset=dataset, pair_id=pair_id, api=api, route=route, status=status,
                processing_ms=processing, process_cpu_ms=cpu, client_ms=total_ms, rss_mib=memory)


def summarize(rows):
    summary = []
    for dataset in ("CALFW", "XQLFW"):
        for api in sorted({r["api"] for r in rows}):
            group = [r for r in rows if (r["dataset"], r["api"]) == (dataset, api)]
            processing = [r["processing_ms"] for r in group]
            cpu = [r["process_cpu_ms"] for r in group]
            summary.append(dict(dataset=dataset, api=api, pairs=len(group),
                                fallback=sum(r["route"] == "raw_fallback" for r in group),
                                processing_p50_ms=median(processing), processing_p95_ms=p95(processing),
                                cpu_mean_ms=mean(cpu), effective_cpu_cores=sum(cpu) / sum(processing),
                                client_p95_ms=p95([r["client_ms"] for r in group]),
                                rss_max_mib=max(r["rss_mib"] for r in group)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-python", type=Path, required=True)
    parser.add_argument("--final-python", type=Path, required=True)
    parser.add_argument("--final-models", type=Path, required=True)
    args = parser.parse_args()
    size = 48
    suites = [new_pairs(dataset, size) for dataset in ("CALFW", "XQLFW")]
    rows = []
    with TemporaryDirectory(prefix="face-matched-") as temporary:
        directory = Path(temporary)
        legacy, final = "face-comparison-local-api", "face-transformer-local-api"
        for name in (legacy, final):
            package = ROOT / "dist" / f"{name}.zip"
            if name == legacy and not package.is_file():
                package = ROOT / "archive/local-api" / package.name
            with ZipFile(package) as archive:
                archive.extractall(directory)
        setups = {
            "AdaFace IR-101 + FaceNet": (args.legacy_python.resolve(), directory / legacy / "current/local_api.py",
                                        {"FACE_COMPARE_MODEL_DIR": str(ROOT / "models")}),
            "FaceTransformer": (args.final_python.resolve(), directory / final / "server.py",
                                {"FACE_TRANSFORMER_MODELS": str(args.final_models.resolve())}),
        }
        # Alternate which package runs first in each half. Run only one server at a time.
        for block, start in enumerate((0, size // 2), 1):
            plan = list(setups) if block == 1 else list(reversed(setups))
            for api in plan:
                log = AUDIT / f"matched_api_{block}_{api.split()[0]}.log"
                with running_server(*setups[api], log) as port:
                    for _, warmup in suites:
                        for sample in warmup:
                            compare(port, sample, api)
                    for matches in zip(*(samples[start:start + size // 2] for samples, _ in suites)):
                        rows.extend(dict(block=block, **compare(port, sample, api)) for sample in matches)
                print(f"Block {block}: {api} complete", flush=True)
    result = summarize(rows)
    if any(row["pairs"] != size for row in result):
        raise AssertionError("Incomplete matched benchmark")
    write_csv(AUDIT / "matched_api_requests.csv", rows)
    write_csv(AUDIT / "matched_api_summary.csv", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
