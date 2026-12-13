import json
from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

import live_drift as L
import reference as R
from features import CAT, NUM, pickup_features, to_matrix

TODAY = date(2026, 12, 13)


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


def week(root, zones, pred=10.0, seed=0, n=200, end=TODAY):
    for i in range(7):
        write_day(root, end - timedelta(days=i), zones, n=n, pred=pred, seed=seed + i)


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "LIVE", tmp_path / "live")
    monkeypatch.setattr(L, "MODELS", tmp_path / "models")
    return tmp_path


def bundle_with_profile(root, zones):
    """Model v0 whose training data looked like traffic from `zones`."""
    week(root / "train", zones, seed=100, n=400, end=date(2026, 1, 7))
    df = pickup_features(pl.concat([pl.read_parquet(f) for f in sorted((root / "train").rglob("*.parquet"))]))
    out = root / "models" / "v0"
    out.mkdir(parents=True)
    (out / R.FILE).write_text(json.dumps(R.build(to_matrix(df, CAT + NUM), CAT + NUM, df["prediction"].to_numpy())))


def test_traffic_like_training_is_ok_and_shifted_traffic_is_flagged(dirs):
    bundle_with_profile(dirs, zones=[1, 2, 3])
    week(L.LIVE, zones=[1, 2, 3])
    t = L.report(days=7, today=TODAY)["vs_training"]
    assert t["status"] == "ok" and t["model_version"] == "v0"
    assert all(c["flag"] == "ok" for c in t["columns"])

    week(L.LIVE, zones=[7, 8, 9], pred=25.0, seed=20)          # new zones, longer trips
    flags = {c["column"]: c["flag"] for c in L.report(days=7, today=TODAY)["vs_training"]["columns"]}
    assert flags["PULocationID"] == "MAJOR" and flags["prediction"] == "MAJOR"


def test_week_over_week_is_ok_then_flags_a_sudden_shift(dirs):
    week(L.LIVE, zones=[1, 2, 3], end=TODAY - timedelta(days=7))   # previous week
    week(L.LIVE, zones=[1, 2, 3], seed=10)                         # this week, same traffic
    p = L.report(days=7, today=TODAY)["vs_previous"]
    assert p["status"] == "ok" and all(c["flag"] == "ok" for c in p["columns"])

    week(L.LIVE, zones=[7, 8, 9], pred=25.0, seed=20)
    flags = {c["column"]: c["flag"] for c in L.report(days=7, today=TODAY)["vs_previous"]["columns"]}
    assert flags["PULocationID"] == "MAJOR" and flags["prediction"] == "MAJOR"


def test_old_bundle_without_profile_is_reported_not_flagged(dirs):
    (L.MODELS / "v0").mkdir(parents=True)                          # bundle from before profiles
    week(L.LIVE, zones=[1, 2, 3])
    assert L.report(days=7, today=TODAY)["vs_training"]["status"].startswith("no training profile in v0")


def test_too_little_traffic_is_reported_not_flagged(dirs):
    bundle_with_profile(dirs, zones=[1])
    write_day(L.LIVE, TODAY, zones=[1], n=10)
    r = L.report(days=1, today=TODAY)
    assert r["vs_training"]["status"].startswith("not enough traffic")
    assert r["vs_previous"]["status"].startswith("not enough traffic")
