"""Replay real trips the model has never seen through the online API, then load it.

Three questions, each answered with numbers:
1. Parity: does the deployed API predict exactly what the batch code predicts for the same trips?
2. Accuracy: do bookings plus their real durations (live accuracy, in PostgreSQL) give the same error
   as the batch evaluation of the same trips?
3. Load: latency and throughput through the Service, and which pods served the requests.

Trips are sent as a booking knows them: pickup time and zone, destination zone, passengers. No vendor
and no final rate code, so models trained before v0.17.0 are judged as a booking would use them.

Run, from a folder where data/ and models/ may be written (scripts/aws.sh replay runs it in the cluster):
    python src/bsl/replay.py --url http://bsl-serve --month latest --trips 2000 --load 4:60,32:240
--month latest is the newest month in the production history. --load is a list of concurrency:seconds
steps: a light one for latency, a heavy one to make the autoscaler add a pod.
Repeatable: each booking's Idempotency-Key comes from its trip, so a second run books nothing twice.
"""
import argparse
import hashlib
import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import requests

import ingest
import score
from features import pickup_features, to_matrix

PARITY_TOLERANCE = 0.011        # the API rounds to 2 decimals; float32 adds a little more
HISTORY = Path("data/reports/production_history.csv")


def sample(month, n, seed=42):
    """n trips of that month from the raw TLC file, cleaned as the batch pipeline cleans them."""
    pickup, dropoff = pl.col("tpep_pickup_datetime"), pl.col("tpep_dropoff_datetime")
    df = (pl.scan_parquet(ingest.download(month))
            .with_row_index("row_id")
            .filter(pickup.dt.strftime("%Y-%m") == month)
            .with_columns(((dropoff - pickup).dt.total_seconds() / 60).alias("duration_min"))
            .filter(pl.col("duration_min").is_between(1, 120)
                    & pl.col("PULocationID").is_between(1, 265) & pl.col("DOLocationID").is_between(1, 265)
                    & (pl.col("passenger_count").is_null() | pl.col("passenger_count").is_between(0, 9)))
            .select("row_id", "tpep_pickup_datetime", "PULocationID", "DOLocationID", "passenger_count",
                    "VendorID", "RatecodeID", "duration_min")
            .collect())
    return df.sample(min(n, df.height), seed=seed)


def trip_json(row):
    """A sampled row as the API's request body: only what a booking knows."""
    pc = row["passenger_count"]
    return {"pickup_datetime": row["tpep_pickup_datetime"].isoformat(), "pickup_zone": int(row["PULocationID"]),
            "dropoff_zone": int(row["DOLocationID"]), "passenger_count": None if pc is None else int(pc)}


def booking_key(month, row):
    """Idempotency-Key: the same trip gets the same key on every run, so a re-run books nothing twice.
    The content hash keeps a republished TLC file (rows renumbered) from reusing a key for another trip."""
    digest = hashlib.sha1(json.dumps(trip_json(row), sort_keys=True).encode()).hexdigest()[:10]
    return f"replay-{month}-{row['row_id']}-{digest}"


def batch_predictions(df, version, booking=True):
    """The batch code path on the same trips: raw columns -> features -> bundle lookups -> model.
    booking=True: vendor and rate code unknown, as in the requests. False: the values the trip record
    has at its end, as the monthly batch scores them."""
    model, spec = score.load_bundle(version)
    vendor, rate = ((pl.lit(None), pl.lit(None)) if booking else (pl.col("VendorID"), pl.col("RatecodeID")))
    frame = df.select(
        pl.col("tpep_pickup_datetime").cast(pl.Datetime("us")),
        pl.col("PULocationID").cast(pl.Int32), pl.col("DOLocationID").cast(pl.Int32),
        vendor.cast(pl.Int32).alias("VendorID"), rate.cast(pl.Int64).alias("RatecodeID"),
        pl.col("passenger_count").cast(pl.Int64))
    derived = score.add_derived(pickup_features(frame), spec)
    return model.predict(to_matrix(derived, spec["features"] + spec.get("derived", []), spec["dtype"]))


def sessions(factory):
    """One HTTP session per thread: connections are reused, never shared between threads."""
    local = threading.local()

    def get():
        if not hasattr(local, "s"):
            local.s = factory()
        return local.s
    return get


def book_and_close(url, month, rows, session, concurrency=8):
    """Each trip as a booking, then its real duration as the outcome. Returns online predictions."""
    def one(row):
        s = session()
        r = s.post(f"{url}/bookings", json=trip_json(row), timeout=30,
                   headers={"idempotency-key": booking_key(month, row)})
        if r.status_code not in (200, 201):
            return r.status_code, None
        booking = r.json()
        o = s.post(f"{url}/bookings/{booking['booking_id']}/outcome", timeout=30,
                   json={"actual_min": round(float(row["duration_min"]), 2)})
        return (r.status_code if o.status_code == 200 else o.status_code), booking["prediction"]["duration_min"]

    with ThreadPoolExecutor(concurrency) as pool:
        results = list(pool.map(one, rows))
    codes = Counter(code for code, _ in results)
    preds = np.array([np.nan if p is None else p for _, p in results], dtype=np.float64)
    return preds, codes


def live_accuracy(url, month, version, session):
    """MAE and bias of the replayed month, from the live_accuracy view (trip-weighted over days)."""
    rows = [r for r in session().get(f"{url}/accuracy", params={"since": f"{month}-01"}, timeout=30).json()
            if r["day"].startswith(month) and r["model_version"] == version]
    trips = sum(r["trips"] for r in rows)
    if not trips:
        return {"trips": 0}
    return {"trips": trips, "mae": sum(r["trips"] * r["mae_min"] for r in rows) / trips,
            "bias": sum(r["trips"] * r["bias_min"] for r in rows) / trips}


def production_mae(month):
    """The full month's batch MAE from the production history, if this folder has it."""
    if not HISTORY.exists():
        return None
    row = pl.read_csv(HISTORY).filter(pl.col("month") == month)
    return None if row.is_empty() else {"mae": row["mae"][0], "champion": row["champion"][0]}


def load(url, trips, seconds, concurrency, new_session, reconnect=10.0):
    """Closed loop: `concurrency` callers send /predict back to back for `seconds`.
    A Service balances connections, not requests: a kept-alive connection stays on its pod, so a pod
    the autoscaler adds gets nothing from it. Each caller reconnects every `reconnect` seconds, as a
    stream of new clients would."""
    deadline = time.monotonic() + seconds
    found = []

    def caller(k):
        s, lat, server, pods, errors, i = new_session(), [], [], Counter(), 0, k
        since = time.monotonic()
        while time.monotonic() < deadline:
            if time.monotonic() - since > reconnect:
                old, s, since = s, new_session(), time.monotonic()
                if old is not s:
                    old.close()
            t0 = time.perf_counter()
            try:
                r = s.post(f"{url}/predict", json=trips[i % len(trips)], timeout=30)
                ok = r.status_code == 200
            except requests.RequestException:
                ok, r = False, None
            lat.append((time.perf_counter() - t0) * 1000)
            if ok:
                server.append(float(r.headers.get("x-process-time-ms", "nan")))
                pods[r.headers.get("x-served-by", "?")] += 1
            else:
                errors += 1
            i += concurrency
        found.append((lat, server, pods, errors))

    t0 = time.monotonic()
    with ThreadPoolExecutor(concurrency) as pool:
        list(pool.map(caller, range(concurrency)))
    elapsed = time.monotonic() - t0
    lat = np.concatenate([np.array(f[0]) for f in found]) if found else np.array([])
    server = np.concatenate([np.array(f[1]) for f in found]) if found else np.array([])
    pods = sum((f[2] for f in found), Counter())
    errors = sum(f[3] for f in found)
    pct = (lambda a, q: float(np.percentile(a, q)) if len(a) else float("nan"))
    return {"requests": len(lat), "errors": errors, "per_second": len(lat) / elapsed if elapsed else 0.0,
            "p50": pct(lat, 50), "p95": pct(lat, 95), "p99": pct(lat, 99), "server_p50": pct(server, 50),
            "pods": dict(pods)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--month", default="latest", help="YYYY-MM, or latest: the newest month in the production history")
    p.add_argument("--trips", type=int, default=2000)
    p.add_argument("--concurrency", type=int, default=8, help="bookings in flight at once")
    p.add_argument("--load", default="4:60,32:240", help="concurrency:seconds steps; empty for none")
    a = p.parse_args(argv)
    steps = [tuple(map(int, x.split(":"))) for x in a.load.split(",") if x]
    session = sessions(requests.Session)
    url, ok = a.url.rstrip("/"), True

    version = session().get(f"{url}/health", timeout=30).json()["model_version"]
    if not (score.MODELS / version).exists() or (a.month == "latest" and not HISTORY.exists()):
        import restore_state                                # the production state: bundles and history
        restore_state.main()
    if a.month == "latest":
        a.month = pl.read_csv(HISTORY).filter(pl.col("status") == "ok")["month"].max()
    df = sample(a.month, a.trips)
    rows = df.to_dicts()
    meta = json.loads((score.MODELS / version / "meta.json").read_text())
    last_seen = max(meta["train_partition"].split(",") + [meta.get("valid_partition") or ""])
    unseen = "never seen by" if a.month > last_seen else "inside the training data of"
    print(f"== {len(rows)} real trips from {a.month} ({unseen} {version}), as bookings know them", flush=True)

    batch = batch_predictions(df, version)
    t0 = time.monotonic()
    online, codes = book_and_close(url, a.month, rows, session, a.concurrency)
    print(f"booked and closed in {time.monotonic() - t0:.0f} s: {dict(codes)} (201 new, 200 replayed)")
    if set(codes) - {200, 201}:
        ok = False
        print("FAIL: some bookings or outcomes failed")

    print("== parity: the deployed API against the batch code, trip by trip")
    diff = np.abs(online - np.round(batch.astype(np.float64), 2))
    bad = int(np.sum(~(diff <= PARITY_TOLERANCE)))
    print(f"  largest difference {np.nanmax(diff):.4f} min; {bad} of {len(diff)} trips differ")
    if bad:
        ok = False
        print("FAIL: online and batch predictions differ: train/serve skew or a different bundle")

    print("== accuracy: live (bookings + outcomes in PostgreSQL) against batch, same trips")
    actual = df["duration_min"].to_numpy()
    live = live_accuracy(url, a.month, version, session)
    batch_mae = float(np.mean(np.abs(batch - actual)))
    full = batch_predictions(df, version, booking=False)
    print(f"  batch, booking fields        MAE {batch_mae:.2f} min, bias {float(np.mean(batch - actual)):+.2f}")
    if live["trips"]:
        print(f"  live accuracy, same fields   MAE {live['mae']:.2f} min, bias {live['bias']:+.2f}  ({live['trips']} trips)")
        if abs(live["mae"] - batch_mae) > 0.05:
            ok = False
            print("FAIL: live accuracy does not match the batch evaluation of the same trips")
    else:
        ok = False
        print("FAIL: no live accuracy rows for this month")
    print(f"  batch, + vendor, rate code   MAE {float(np.mean(np.abs(full - actual))):.2f} min: "
          f"fields the trip record has, a booking does not")
    prod = production_mae(a.month)
    if prod:
        print(f"  production, whole month      MAE {prod['mae']:.2f} min ({prod['champion']}, all fields)")

    trips = [trip_json(x) for x in rows]
    for concurrency, seconds in steps:
        print(f"== load: {concurrency} callers on /predict for {seconds} s, through the Service", flush=True)
        r = load(url, trips, seconds, concurrency, requests.Session)
        print(f"  {r['requests']} requests, {r['errors']} errors, {r['per_second']:.0f} per second")
        print(f"  latency p50 {r['p50']:.0f} ms, p95 {r['p95']:.0f} ms, p99 {r['p99']:.0f} ms "
              f"(time inside the API, p50: {r['server_p50']:.1f} ms)")
        for pod, n in sorted(r["pods"].items()):
            print(f"  served by {pod}: {n}")
        if r["errors"] > 0.01 * max(r["requests"], 1):
            ok = False
            print("FAIL: more than 1% of requests failed")

    print("== replay passed" if ok else "== replay FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
