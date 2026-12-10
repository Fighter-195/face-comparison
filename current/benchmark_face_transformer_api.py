"""Measure the FaceTransformer API with synchronized localhost multipart uploads."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import csv
from hashlib import sha256
from http.client import HTTPConnection
import json
import math
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
from threading import Barrier
from time import monotonic, perf_counter, sleep

import numpy as np

from benchmark_local_api import multipart_body
from dataset import write_csv


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "runs/verification-audit"
CUTOFFS = {"aligned": 0.7791965007781982, "raw_fallback": 0.6983886957168579}


def test_identity(filename):
    person = Path(filename).stem.rsplit("_", 1)[0]
    return int.from_bytes(sha256(f"study-2026:{person}".encode()).digest()[:4], "big") % 100 >= 75


def fixtures():
    dataset = ROOT / "datasets/XQLFW"
    with (dataset / "pairs.csv").open(newline="", encoding="utf-8") as stream:
        pairs = [p for p in csv.DictReader(stream)
                 if all(test_identity(p[key]) for key in ("image_a", "image_b"))]
    with np.load(AUDIT / "XQLFW_face_transformer_vectors_center_retry.npz", allow_pickle=False) as archive:
        aligned = set(archive["aligned_names"])
        vectors = dict(zip(archive["complete_names"], archive["complete_vectors"]))
    groups = {key: [] for key in CUTOFFS}
    order = np.random.default_rng(52).permutation(len(pairs))
    for index in order:
        row = pairs[index]
        a, b = row["image_a"], row["image_b"]
        route = "aligned" if a in aligned and b in aligned else "raw_fallback"
        score = float(np.clip(np.einsum("i,i->", vectors[a], vectors[b]), -1, 1))
        groups[route].append((route, score, *multipart_body(dataset / "raw" / a, dataset / "raw" / b)))
        if len(groups["aligned"]) >= 28 and len(groups["raw_fallback"]) >= 4:
            break
    if min(len(groups["aligned"]) // 7, len(groups["raw_fallback"])) < 4:
        raise RuntimeError("Insufficient calibration-independent performance fixtures")
    return [item for offset in range(4)
            for item in [*groups["aligned"][7 * offset:7 * (offset + 1)], groups["raw_fallback"][offset]]]


def request(port, method, path, body=None, content_type=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        headers = {"Content-Type": content_type} if content_type else {}
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        return response.status, json.loads(response.read()), response.getheader("Retry-After")
    finally:
        connection.close()


def submit(port, fixture, gate=None):
    route, score, boundary, body = fixture
    if gate:
        gate.wait()
    began = perf_counter()
    status, response, retry_after = request(port, "POST", "/compare", body, f"multipart/form-data; boundary={boundary}")
    client_ms = (perf_counter() - began) * 1000
    if status == 503:
        if retry_after != "1":
            raise AssertionError("Queue refusal must tell clients when to retry")
        return dict(status=status, route=route, client_ms=client_ms)
    cutoff = CUTOFFS[route]
    verdict = "SAME_PERSON" if score >= cutoff else "DIFFERENT_PERSON"
    if (status != 200 or response["route"] != route or response["cutoff_score"] != cutoff
            or response["verdict"] != verdict or abs(response["similarity_score"] - score) > 5e-6):
        raise AssertionError(f"Incorrect API response on {route}: {status}, {response}")
    return dict(status=status, route=route, client_ms=client_ms, **response["metrics"])


def worker_ready(port, process):
    end = monotonic() + 60
    while monotonic() < end and process.poll() is None:
        try:
            status, result, _ = request(port, "GET", "/health")
            if status == 200 and result["cutoffs"] == CUTOFFS:
                return
        except OSError:
            sleep(.2)
    raise RuntimeError("FaceTransformer API did not become ready")


def p95(values):
    ordered = sorted(values)
    return ordered[math.ceil(.95 * len(ordered)) - 1]


def measure(ports, samples, max_pending):
    workers = len(ports)
    with ThreadPoolExecutor(max_workers=16) as pool:
        for port in ports:
            for start in (0, 4):
                warm = pool.map(lambda item: submit(port, item), samples[start:start + 4])
                if not all(row["status"] == 200 for row in warm):
                    raise AssertionError("Warm-up request was refused")
        rows = []
        summary = []
        for width, repeats in ((1, 32), (4, 12), (8, 12), (16, 12)):
            batch_rates = []
            for repeat in range(repeats):
                gate = Barrier(width + 1)
                batch = [(repeat * width + i) % len(samples) for i in range(width)]
                futures = [pool.submit(submit, ports[(repeat + i) % workers], samples[index], gate)
                           for i, index in enumerate(batch)]
                began = perf_counter()
                gate.wait()
                responses = [future.result() for future in futures]
                successes = sum(row["status"] == 200 for row in responses)
                batch_rates.append(successes / (perf_counter() - began))
                rows.extend(dict(workers=workers, max_pending=max_pending, concurrent=width, burst=repeat + 1,
                                 replica=(repeat + i) % workers + 1, fixture=index + 1, **response)
                            for i, (index, response) in enumerate(zip(batch, responses)))
            accepted = [row for row in rows if row["concurrent"] == width and row["status"] == 200]
            processing = [row["processing_ms"] for row in accepted]
            cpu = [row["process_cpu_ms"] for row in accepted]
            summary.append(dict(workers=workers, max_pending=max_pending, concurrent=width, bursts=repeats,
                                requests=width * repeats, accepted=len(accepted), rejected=width * repeats - len(accepted),
                                accepted_fallback=sum(row["route"] == "raw_fallback" for row in accepted),
                                processing_p50_ms=statistics.median(processing), processing_p95_ms=p95(processing),
                                queue_p95_ms=p95([row["queue_ms"] for row in accepted]),
                                client_p95_ms=p95([row["client_ms"] for row in accepted]),
                                cpu_mean_ms=statistics.mean(cpu), effective_cores=sum(cpu) / sum(processing),
                                worker_rss_max_mib=max(row["rss_mib"] for row in accepted),
                                completed_per_second=statistics.median(batch_rates)))
            print(summary[-1], flush=True)
    return rows, summary


@contextmanager
def server_instance(model_dir, max_pending, workers, replica):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    log_path = AUDIT / f"face_transformer_api_{workers}worker_{replica}.log"
    with log_path.open("w", encoding="utf-8") as log:
        server = subprocess.Popen(
            [sys.executable, str(ROOT / "local_api/server.py"), "--port", str(port),
             "--max-pending", str(max_pending)],
            env={**os.environ, "FACE_TRANSFORMER_MODELS": str(model_dir)}, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            worker_ready(port, server)
            yield port
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait(timeout=20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), nargs="+", default=[1, 2])
    parser.add_argument("--max-pending", type=int, default=8)
    args = parser.parse_args()
    if args.max_pending < 4:
        parser.error("benchmark warm-up requires at least four admitted requests")
    model_dir = args.model_dir.resolve()
    samples = fixtures()
    results, summaries = [], []
    for workers in args.workers:
        with ExitStack() as stack:
            ports = [stack.enter_context(server_instance(model_dir, args.max_pending, workers, replica))
                     for replica in range(1, workers + 1)]
            rows, summary = measure(ports, samples, args.max_pending)
        results.extend(rows)
        summaries.extend(summary)
        columns = list(max(results, key=len))
        write_csv(AUDIT / "face_transformer_http_requests.csv", [{k: row.get(k, "") for k in columns} for row in results])
        write_csv(AUDIT / "face_transformer_http_summary.csv", summaries)


if __name__ == "__main__":
    main()
