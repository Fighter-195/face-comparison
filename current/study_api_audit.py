"""Run the existing localhost upload benchmark and assert both API routes."""
import json
import socket
import subprocess
import sys
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen

from benchmark_local_api import run_benchmark
from dataset import write_csv
from study_embeddings import OUT, ROOT
from study_profile import fixtures


def main():
    with (ROOT / "current/local_api_calibration.json").open(encoding="utf-8") as stream:
        cutoffs = json.load(stream)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    logfile = OUT / "api_server.log"
    rows = []
    with logfile.open("w", encoding="utf-8") as stream:
        server = subprocess.Popen([sys.executable, "-u", "current/local_api.py", "--port", str(port)],
                                  stdout=stream, stderr=subprocess.STDOUT)
        try:
            end = monotonic() + 60
            while monotonic() < end and server.poll() is None:
                try:
                    with urlopen(f"{url}/health", timeout=1) as response:
                        if json.load(response) == {"status": "ready"}:
                            break
                except (OSError, URLError):
                    sleep(0.5)
            else:
                raise RuntimeError(f"Local API did not become ready. See {logfile}")
            with urlopen(f"{url}/usage", timeout=3) as response:
                (OUT / "api_usage.json").write_text(json.dumps(json.load(response), indent=2))
            raw_rows = []
            for fallback, expected in ((False, "AdaFaceIR101"), (True, "FaceNet")):
                pair = fixtures(fallback=fallback)[0]
                model_label = "FaceNet raw-image fallback" if fallback else expected
                warm = []
                run_benchmark(url, *pair, [1], 1, 30, expected, responses_out=warm)
                if warm[0]["status"] != 200 or warm[0]["model"] != model_label:
                    raise AssertionError(("Unexpected model or status", warm))
                requests = []
                summary = run_benchmark(url, *pair, [1, 2, 4, 8, 16], 4, 30, expected,
                                        responses_out=requests)
                if any(row["status"] != 200 or row["model"] != model_label for row in requests):
                    raise AssertionError("Unexpected model or HTTP status during benchmark")
                for row in requests:
                    cutoff = cutoffs[expected]
                    expected_verdict = "SAME_PERSON" if row["similarity_score"] >= cutoff else "DIFFERENT_PERSON"
                    if row["cutoff_score"] != cutoff or row["verdict"] != expected_verdict:
                        raise AssertionError(f"Unexpected cutoff or verdict for {expected}")
                rows.extend(summary)
                raw_rows.extend(requests)
            write_csv(OUT / "api_http_bursts.csv", rows)
            write_csv(OUT / "api_http_requests.csv", raw_rows)
        finally:
            server.terminate()
            server.wait(timeout=10)
    print(f"Saved {len(rows)} actual HTTP bursts across two scoring routes")


if __name__ == "__main__":
    main()
