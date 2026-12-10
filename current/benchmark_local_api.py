import argparse
import concurrent.futures
import csv
import json
import math
import statistics
import threading
import time
import uuid
from http.client import HTTPConnection, HTTPSConnection, HTTPException
from pathlib import Path
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE_A = ROOT / "models" / "comparison" / "AdaFace" / "face_alignment" / "test_images" / "img1.jpeg"
DEFAULT_IMAGE_B = ROOT / "models" / "comparison" / "AdaFace" / "face_alignment" / "test_images" / "img2.jpeg"


def multipart_body(image_a, image_b):
    boundary = uuid.uuid4().hex
    chunks = []
    for field, path in (("image_a", image_a), ("image_b", image_b)):
        chunks.extend(
            [
                f"--{boundary}\r\n".encode(),
                (
                    f'Content-Disposition: form-data; name="{field}"; '
                    f'filename="{path.name}"\r\n'
                ).encode(),
                b"Content-Type: application/octet-stream\r\n\r\n",
                path.read_bytes(),
                b"\r\n",
            ]
        )
    chunks.append(f"--{boundary}--\r\n".encode())
    return boundary, b"".join(chunks)


def send_request(parsed_url, route, payload, boundary, timeout):
    started = time.perf_counter()
    connection_type = HTTPSConnection if parsed_url.scheme == "https" else HTTPConnection
    port = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
    connection = connection_type(parsed_url.hostname, port, timeout=timeout)
    try:
        connection.request(
            "POST",
            route,
            body=payload,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(payload)),
            },
        )
        response = connection.getresponse()
        body = response.read()
        elapsed_ms = (time.perf_counter() - started) * 1000
        data = json.loads(body.decode("utf-8"))
        metrics = data.get("metrics", {})
        success = response.status == 200
        return {
            "status": response.status,
            "client_ms": elapsed_ms,
            "processing_ms": metrics.get("processing_time_ms"),
            "server_cpu_ms": metrics.get("process_cpu_time_ms"),
            "model": metrics.get("model"),
            "similarity_score": data.get("similarity_score"),
            "cutoff_score": data.get("cutoff_score"),
            "verdict": data.get("verdict"),
            "error": "" if success else str(data.get("detail", body[:500].decode("utf-8", "replace"))),
        }
    except (OSError, TimeoutError, HTTPException, json.JSONDecodeError) as error:
        return {
            "status": "TIMEOUT_OR_ERROR",
            "client_ms": (time.perf_counter() - started) * 1000,
            "processing_ms": None,
            "server_cpu_ms": None,
            "model": None,
            "similarity_score": None,
            "cutoff_score": None,
            "verdict": None,
            "error": f"{type(error).__name__}: {error}",
        }
    finally:
        connection.close()


def percentile95(values):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def run_benchmark(url, image_a, image_b, bursts, repeats, timeout, label, *, responses_out=None):
    parsed_url = urlparse(url)
    if parsed_url.scheme not in ("http", "https") or not parsed_url.hostname:
        raise ValueError(f"Invalid API URL: {url}")
    route = parsed_url.path.rstrip("/") + "/compare"
    if route == "/compare":
        route = "/compare"
    boundary, payload = multipart_body(image_a, image_b)
    results = []

    for burst in bursts:
        for repeat in range(1, repeats + 1):
            gate = threading.Barrier(burst + 1)

            def submit():
                gate.wait()
                return send_request(parsed_url, route, payload, boundary, timeout)

            with concurrent.futures.ThreadPoolExecutor(max_workers=burst) as pool:
                futures = [pool.submit(submit) for _ in range(burst)]
                batch_started = time.perf_counter()
                gate.wait()
                responses = [future.result() for future in futures]
                batch_ms = (time.perf_counter() - batch_started) * 1000

            if responses_out is not None:
                responses_out.extend(dict(configuration=label, burst_requests=burst, repeat=repeat, **row)
                                     for row in responses)
            successful = [response for response in responses if response["status"] == 200]
            client_times = [response["client_ms"] for response in successful]
            processing_times = [
                response["processing_ms"]
                for response in successful
                if response["processing_ms"] is not None
            ]
            cpu_times = [
                response["server_cpu_ms"]
                for response in successful
                if response["server_cpu_ms"] is not None
            ]
            record = {
                "configuration": label,
                "burst_requests": burst,
                "repeat": repeat,
                "successes": len(successful),
                "failures_or_timeouts": burst - len(successful),
                "batch_elapsed_ms": round(batch_ms, 2),
                "slowest_client_ms": round(max(client_times), 2) if client_times else None,
                "p95_client_ms": round(percentile95(client_times), 2) if client_times else None,
                "mean_processing_ms": round(statistics.mean(processing_times), 2) if processing_times else None,
                "mean_server_cpu_ms": round(statistics.mean(cpu_times), 2) if cpu_times else None,
                "throughput_per_second": round(len(successful) / (batch_ms / 1000), 2) if batch_ms else None,
                "model": successful[0]["model"] if successful else None,
                "errors": " | ".join(response["error"] for response in responses if response["error"]),
            }
            results.append(record)
            print(
                f"{label} burst={burst} repeat={repeat}: "
                f"batch={record['batch_elapsed_ms']}ms, "
                f"slowest={record['slowest_client_ms']}ms, "
                f"p95={record['p95_client_ms']}ms, "
                f"throughput={record['throughput_per_second']}/s, "
                f"success={len(successful)}/{burst}"
            )
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Measure local face API latency under simultaneous request bursts."
    )
    parser.add_argument("--url", required=True, help="Base API URL, for example http://127.0.0.1:8001")
    parser.add_argument("--label", required=True, help="Worker configuration label for the report")
    parser.add_argument("--image-a", type=Path, default=DEFAULT_IMAGE_A)
    parser.add_argument("--image-b", type=Path, default=DEFAULT_IMAGE_B)
    parser.add_argument("--bursts", default="1,2,4,8,16")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--csv", type=Path, default=ROOT / "runs" / "local-api-concurrency-benchmark.csv")
    args = parser.parse_args()

    if not args.image_a.is_file() or not args.image_b.is_file():
        parser.error("Both image files must exist.")
    if args.repeats < 1 or args.timeout <= 0:
        parser.error("--repeats and --timeout must be positive.")
    try:
        bursts = [int(value) for value in args.bursts.split(",")]
    except ValueError:
        parser.error("--bursts must be comma-separated positive integers.")
    if not bursts or any(value < 1 for value in bursts):
        parser.error("--bursts must be comma-separated positive integers.")

    records = run_benchmark(
        args.url.rstrip("/"),
        args.image_a,
        args.image_b,
        bursts,
        args.repeats,
        args.timeout,
        args.label,
    )
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not args.csv.exists() or args.csv.stat().st_size == 0
    with args.csv.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        if write_header:
            writer.writeheader()
        writer.writerows(records)
    print(f"Results appended to {args.csv}")


if __name__ == "__main__":
    main()
