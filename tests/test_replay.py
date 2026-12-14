"""The replay's own logic, against the real API in a test client: sampling, the batch code path it
compares with, and the load loop. Bookings need PostgreSQL: they run only with a test database."""
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import replay as R
from test_serve import client  # noqa: F401  (pytest fixture)
from test_db import fresh_db  # noqa: F401  (pytest fixture)

URL = "http://testserver"


def raw_month(ym, n=500):
    """A raw TLC-like month with the defects the replay must clean: rows of another month, broken
    durations, out-of-range passenger counts and zones."""
    out = Path("data/raw") / f"ym={ym}" / "part-0.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    y, m = map(int, ym.split("-"))
    pick = [datetime(y, m, 1) + timedelta(minutes=int(x)) for x in rng.integers(0, 27 * 24 * 60, n)]
    minutes = rng.uniform(2, 60, n)
    minutes[:10] = 0.5                                    # broken: under a minute
    pick[10:15] = [datetime(y, m, 1) - timedelta(days=3)] * 5   # another month
    passengers = rng.integers(1, 5, n).astype(float)
    passengers[15:20] = 12                                # impossible
    passengers[20:30] = np.nan                            # missing: allowed
    pl.DataFrame({
        "VendorID": rng.choice([1, 2], n).astype(np.int32), "tpep_pickup_datetime": pick,
        "tpep_dropoff_datetime": [p + timedelta(minutes=float(d)) for p, d in zip(pick, minutes)],
        "passenger_count": passengers, "RatecodeID": rng.choice([1, 2], n).astype(float),
        "PULocationID": rng.integers(1, 5, n).astype(np.int32), "DOLocationID": rng.integers(1, 5, n).astype(np.int32),
    }).with_columns(pl.col("passenger_count").fill_nan(None)).write_parquet(out)


def test_sample_cleans_as_the_batch_pipeline_does(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw_month("2026-10")
    df = R.sample("2026-10", 10_000)
    assert df.height == 500 - 10 - 5 - 5                  # everything kept except the 20 broken rows
    assert df["duration_min"].min() >= 1 and df["passenger_count"].max() <= 9
    assert df["passenger_count"].null_count() == 10
    assert df["tpep_pickup_datetime"].dt.month().unique().to_list() == [10]
    assert R.sample("2026-10", 50).height == 50 and R.sample("2026-10", 50)["row_id"].equals(R.sample("2026-10", 50)["row_id"])
    body = R.trip_json(df.to_dicts()[0])
    assert set(body) == {"pickup_datetime", "pickup_zone", "dropoff_zone", "passenger_count"}


def test_batch_path_equals_the_api_trip_by_trip(client):
    """The replay's parity check is only as good as its batch side: it must match /predict exactly."""
    raw_month("2026-10")
    df = R.sample("2026-10", 200)
    batch = R.batch_predictions(df, "v0")
    online = np.array([client.post("/predict", json=R.trip_json(r)).json()["duration_min"] for r in df.to_dicts()])
    assert np.max(np.abs(online - np.round(batch, 2))) <= R.PARITY_TOLERANCE


def test_load_reports_latency_and_the_serving_pod(client):
    raw_month("2026-10")
    trips = [R.trip_json(r) for r in R.sample("2026-10", 20).to_dicts()]
    r = R.load(URL, trips, seconds=1, concurrency=2, new_session=lambda: client, reconnect=0.2)
    assert r["requests"] > 0 and r["errors"] == 0 and r["p50"] <= r["p95"] <= r["p99"]
    assert sum(r["pods"].values()) == r["requests"] and "?" not in r["pods"]   # every answer names its pod


needs_db = pytest.mark.skipif(not os.environ.get("BSL_TEST_DATABASE_URL"), reason="needs a test database")


@needs_db
def test_bookings_outcomes_and_live_accuracy_match_batch(client, fresh_db):  # noqa: F811
    raw_month("2026-10")
    df = R.sample("2026-10", 60)
    batch = R.batch_predictions(df, "v0")
    online, codes = R.book_and_close(URL, "2026-10", df.to_dicts(), lambda: client, concurrency=1)
    assert codes == {201: 60}
    assert np.max(np.abs(online - np.round(batch, 2))) <= R.PARITY_TOLERANCE
    live = R.live_accuracy(URL, "2026-10", "v0", lambda: client)
    assert live["trips"] == 60
    assert abs(live["mae"] - np.mean(np.abs(batch - df["duration_min"].to_numpy()))) < 0.05
    _, again = R.book_and_close(URL, "2026-10", df.to_dicts(), lambda: client, concurrency=1)
    assert again == {200: 60}                             # a re-run books nothing twice
    assert R.live_accuracy(URL, "2026-10", "v0", lambda: client)["trips"] == 60
