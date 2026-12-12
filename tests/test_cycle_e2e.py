import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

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
    pl.DataFrame({
        "VendorID": rng.choice([1, 2], n).astype(np.int32),
        "tpep_pickup_datetime": pick,
        "tpep_dropoff_datetime": drop,
        "passenger_count": rng.integers(1, 5, n),
        "RatecodeID": rng.choice([1, 2], n),
        "PULocationID": rng.integers(1, 266, n).astype(np.int32),
        "DOLocationID": rng.integers(1, 266, n).astype(np.int32),
    }).write_parquet(out)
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
    assert list(Path("data/reports").glob("drift_v0_*_vs_2025-01.json"))
    assert Path("models/CHAMPION").read_text().strip() in {"v0", "v202412w12"}
