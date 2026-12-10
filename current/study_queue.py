"""Measure serialized local request service and queue time under synchronized bursts."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
from time import perf_counter, process_time

import numpy as np


def measure_bursts(run_pair, pairs):
    rows = []
    for width in (1, 2, 4, 8):
        samples = []
        throughputs = []
        cpu_ms_per_request = []
        lock = Lock()
        with ThreadPoolExecutor(max_workers=width) as pool:
            for repeat in range(4):
                gate = Barrier(width + 1)

                def request(pair):
                    gate.wait()
                    arrival = perf_counter()
                    with lock:
                        service_start = perf_counter()
                        run_pair(pair)
                        finished = perf_counter()
                    return (arrival, service_start, finished)

                futures = [pool.submit(request, pairs[(repeat * width + i) % len(pairs)])
                           for i in range(width)]
                cpu_start = process_time()
                gate.wait()
                timestamps = np.array([future.result() for future in futures])
                cpu_ms_per_request.append((process_time() - cpu_start) * 1000 / width)
                arrival, start, end = timestamps.T
                throughputs.append(width / (end.max() - arrival.min()))
                samples.extend(np.stack((start-arrival, end-start, end-arrival), axis=1) * 1000)
        queue, service, response = np.percentile(samples, 95, axis=0)
        rows.append(dict(burst=width, repeats=4, requests=len(samples), queue_p95_ms=queue,
                         service_p95_ms=service, response_p95_ms=response,
                         mean_process_cpu_ms_per_request=float(np.mean(cpu_ms_per_request)),
                         median_requests_per_second=float(np.median(throughputs))))
    return rows
