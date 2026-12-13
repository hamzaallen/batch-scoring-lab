import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import yaml

import cycle as C
import features as F
import train as T
import validate as V


def fake_download(ym):
    out = Path("data/raw") / f"ym={ym}" / "part-0.parquet"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(ym.replace("-", "")))
    n = 2000
    y, m = map(int, ym.split("-"))
    pick = [datetime(y, m, 1) + timedelta(minutes=int(x)) for x in rng.integers(0, 27 * 24 * 60, n)]
    drop = [p + timedelta(minutes=float(d)) for p, d in zip(pick, rng.uniform(2, 60, n))]
    df = pl.DataFrame({
        "VendorID": rng.choice([1, 2], n).astype(np.int32),
        "tpep_pickup_datetime": pick,
        "tpep_dropoff_datetime": drop,
        "passenger_count": rng.integers(1, 5, n),
        "RatecodeID": rng.choice([1, 2], n),
        "PULocationID": rng.integers(1, 5, n).astype(np.int32),     # few zones: every route has 30+ trips,
        "DOLocationID": rng.integers(1, 5, n).astype(np.int32),     # so the route-median path is exercised
    })
    gap = pl.Series(rng.random(n) < 0.1)                             # some records lack these, as in TLC data
    df.with_columns(pl.when(gap).then(None).otherwise(pl.col(c)).alias(c)
                    for c in ("passenger_count", "RatecodeID")).write_parquet(out)
    return out


def test_full_cycle_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                       # every path in the code is relative
    monkeypatch.setattr(V, "MIN_ROWS", 100)
    monkeypatch.setattr(C, "available", lambda ym: True)
    monkeypatch.setattr(C, "download", fake_download)

    window = [f"2024-{m:02d}" for m in range(1, 13)]
    for ym in window:
        fake_download(ym)
        F.build(ym)
    T.train(",".join(window), "2024-12", "v0")
    Path("models/CHAMPION").write_text("v0\n")

    assert C.cycle() == 0
    log = json.loads(Path("data/cycles/2025-01.json").read_text())
    assert log["status"] == "ok", log.get("error")
    assert Path("data/output/model=v0/ym=2025-01/part-0.parquet").exists()
    assert Path("models/v202412w12/meta.json").exists()
    reports = list(Path("data/reports").glob("drift_v0_*_vs_2025-01.json"))
    assert reports
    drifted = {c["column"] for c in json.loads(reports[0].read_text())["columns"]}
    assert {"VendorID", "RatecodeID"} <= drifted          # watched for drift, though not model inputs
    assert Path("models/CHAMPION").read_text().strip() in {"v0", "v202412w12"}
    spec = yaml.safe_load(Path("models/v202412w12/feature_spec.yaml").read_text())
    assert spec["derived"] == ["route_median", "zone_distance_km", "route_band_median"]  # derived features...
    assert Path("models/v202412w12/route_bands.parquet").exists()
    assert Path("models/v202412w12/zone_centroids.csv").exists()    # ...the centres shipped too...
    assert Path("models/v202412w12/routes.parquet").exists()       # ...shipped in the bundle...
    profile = json.loads(Path("models/v202412w12/profile.json").read_text())   # ...with its training profile...
    assert "PULocationID" in profile["columns"] and "pickup_month" not in profile["columns"]
    assert Path("data/output/model=v202412w12/ym=2025-01/part-0.parquet").exists()   # ...and scored
