from datetime import date, datetime, timedelta

import numpy as np
import polars as pl

import live_drift as L


def write_day(root, day, zones, n=400, pred=10.0, seed=0):
    rng = np.random.default_rng(seed)
    d = root / f"date={day}"
    d.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({
        "tpep_pickup_datetime": [datetime(day.year, day.month, day.day, int(h)) for h in rng.integers(0, 24, n)],
        "PULocationID": rng.choice(zones, n).astype(np.int32), "DOLocationID": rng.choice(zones, n).astype(np.int32),
        "VendorID": rng.choice([1, 2], n).astype(np.int32), "RatecodeID": np.ones(n, dtype=np.int64),
        "passenger_count": rng.choice([1, 2], n).astype(np.int64),
        "prediction": (pred + rng.normal(0, 2, n)).astype(np.float32), "model_version": ["v0"] * n,
    }).write_parquet(d / "part-1-1.parquet")


def test_stable_traffic_is_ok_and_shifted_traffic_is_flagged(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "LIVE", tmp_path)
    today = date(2026, 12, 13)
    for i in range(14):                                         # two 7-day windows, 1,400 rows each
        write_day(tmp_path, today - timedelta(days=i), zones=[1, 2, 3], n=200, seed=i)
    r = L.report(days=7, today=today)
    assert r["status"] == "ok" and all(c["flag"] == "ok" for c in r["columns"])

    for i in range(7):                                          # current window: new zones, longer trips
        write_day(tmp_path, today - timedelta(days=i), zones=[7, 8, 9], n=200, pred=25.0, seed=20 + i)
    flags = {c["column"]: c["flag"] for c in L.report(days=7, today=today)["columns"]}
    assert flags["PULocationID"] == "MAJOR" and flags["prediction"] == "MAJOR"


def test_too_little_traffic_is_reported_not_flagged(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "LIVE", tmp_path)
    write_day(tmp_path, date(2026, 12, 13), zones=[1], n=10)
    assert L.report(days=1, today=date(2026, 12, 13))["status"].startswith("not enough traffic")
