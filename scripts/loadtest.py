"""Load test for the online service: latency percentiles and throughput.

Usage (server running):  uv run python scripts/loadtest.py [base_url] [requests_per_level]
Reports client-side latency (what a caller waits) and server-side time (x-process-time-ms),
for single-trip calls at several concurrency levels and for /predict/batch.
"""
import json
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 400
BUDGET_P95_MS = 50                      # single caller, single trip
ZONES = [132, 138, 161, 162, 186, 230, 236, 237, 48, 79]   # airports, Midtown, Upper East Side
random.seed(42)


def trip():
    return {"pickup_datetime": f"2026-11-{random.randint(2, 27):02d}T{random.randint(0, 23):02d}:{random.randint(0, 59):02d}:00",
            "pickup_zone": random.choice(ZONES), "dropoff_zone": random.choice(ZONES),
            "vendor_id": random.choice([1, 2]), "ratecode_id": 1, "passenger_count": random.choice([1, 1, 2, None])}


def post(path, payload):
    req = urllib.request.Request(URL + path, data=json.dumps(payload).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            r.read()
            server = float(r.headers.get("x-process-time-ms", "nan"))
            return (time.perf_counter() - t0) * 1000, server, True
    except (urllib.error.URLError, TimeoutError):
        return (time.perf_counter() - t0) * 1000, float("nan"), False


def wait_ready(timeout=60):
    """Poll /health until the model is loaded, instead of guessing a sleep."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(URL + "/health", timeout=2) as r:
                return json.loads(r.read())["model_version"]
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(1)
    sys.exit(f"server at {URL} not ready after {timeout}s: check its log")


def run(label, concurrency, n, path, make, per_call=1):
    payloads = [make() for _ in range(n)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(concurrency) as ex:
        res = list(ex.map(lambda p: post(path, p), payloads))
    wall = time.perf_counter() - t0
    ms, server = np.array([r[0] for r in res]), np.array([r[1] for r in res])
    errors = sum(not r[2] for r in res)
    p50, p95, p99 = np.percentile(ms, [50, 95, 99])
    print(f"{label:<22}{concurrency:>4}{n * per_call / wall:>9.0f}{p50:>9.1f}{p95:>9.1f}{p99:>9.1f}{(np.nanmedian(server) if np.isfinite(server).any() else float('nan')):>10.1f}{errors:>7}")
    return p95, errors


if __name__ == "__main__":
    print(f"serving {wait_ready()} at {URL}")
    for _ in range(20):                                          # warm-up
        post("/predict", trip())
    print(f"{'':<22}{'conc':>4}{'trips/s':>9}{'p50 ms':>9}{'p95 ms':>9}{'p99 ms':>9}{'server ms':>10}{'errors':>7}")
    p95_single, errors = run("/predict", 1, N, "/predict", trip)
    for c in (4, 16):
        errors += run("/predict", c, N, "/predict", trip)[1]
    errors += run("/predict/batch x100", 1, max(N // 20, 10), "/predict/batch",
                  lambda: {"trips": [trip() for _ in range(100)]}, per_call=100)[1]
    ok = errors == 0 and p95_single <= BUDGET_P95_MS
    print(f"\nbudget: p95 <= {BUDGET_P95_MS} ms for a single caller, no errors -> "
          f"{'PASS' if ok else 'FAIL'} (p95 {p95_single:.1f} ms, {errors} errors)")
    sys.exit(0 if ok else 1)
