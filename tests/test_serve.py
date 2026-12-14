import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import numpy as np
import polars as pl

import features as F
import score
import validate as V
import serve
import train as T
from test_cycle_e2e import fake_download

TRIP = {"pickup_datetime": "2025-01-15T08:30:00", "pickup_zone": 2, "dropoff_zone": 3,
        "vendor_id": 2, "ratecode_id": 1, "passenger_count": 1}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(V, "MIN_ROWS", 100)          # tiny synthetic months
    window = [f"2024-{m:02d}" for m in range(1, 13)]
    for ym in window:
        fake_download(ym)
        F.build(ym)
    T.train(",".join(window[:-1]), window[-1], "v0")       # bundle with a route table
    Path("models/CHAMPION").write_text("v0\n")
    with TestClient(serve.app) as c:                       # runs the startup model load
        yield c


def test_predict_returns_duration_and_version(client):
    r = client.post("/predict", json=TRIP)
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "v0" and body["duration_min"] > 0
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["model_version"] == "v0" and health["reload_error"] is None


def test_invalid_request_is_rejected(client):
    assert client.post("/predict", json={**TRIP, "pickup_zone": 999}).status_code == 422
    assert client.post("/predict", json={k: v for k, v in TRIP.items() if k != "dropoff_zone"}).status_code == 422


def test_missing_optional_fields_are_allowed(client):
    r = client.post("/predict", json={**TRIP, "ratecode_id": None, "passenger_count": None})
    assert r.status_code == 200


def test_online_equals_batch_for_the_same_trips(client):
    """Train/serve skew test: score a month in batch, send the same raw trips online, demand identical output."""
    ym = "2024-12"
    score.run("v0", [ym])
    batch = pl.read_parquet(f"data/output/model=v0/ym={ym}/part-0.parquet", columns=["row_id", "prediction"])
    raw = pl.read_parquet(f"data/raw/ym={ym}/part-0.parquet").with_row_index("row_id")
    rows = batch.join(raw, on="row_id", maintain_order="left")
    trips = [serve.Trip(pickup_datetime=r["tpep_pickup_datetime"], pickup_zone=r["PULocationID"],
                        dropoff_zone=r["DOLocationID"], vendor_id=r["VendorID"],
                        ratecode_id=r["RatecodeID"], passenger_count=r["passenger_count"])
             for r in rows.iter_rows(named=True)]
    online = serve.predict_frame(serve.to_frame(trips)).astype(np.float32)
    assert len(trips) > 1000                                   # many rows: also checks the join keeps order
    np.testing.assert_array_equal(online, rows["prediction"].to_numpy())


def test_root_serves_the_booking_page_and_docs_stay(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"] and 'id="book"' in r.text
    assert client.get("/docs").status_code == 200


def test_zones_lists_bookable_zones_by_name(client):
    zones = client.get("/zones").json()
    assert {"id": 132, "borough": "Queens", "zone": "JFK Airport"} in zones
    assert all(1 <= z["id"] <= 263 for z in zones)


def test_a_booking_needs_no_vendor_or_rate_code(client):
    booking = {k: v for k, v in TRIP.items() if k not in ("vendor_id", "ratecode_id")}
    r = client.post("/predict", json=booking)
    assert r.status_code == 200
    assert r.json()["duration_min"] == client.post("/predict", json=TRIP).json()["duration_min"]   # unused
    assert {"VendorID", "RatecodeID"}.isdisjoint(serve.STATE["current"].spec["features"])


def test_prediction_shows_its_derived_inputs(client):
    body = client.post("/predict", json=TRIP).json()
    assert body["route_median_min"] > 0 and body["route_band_median_min"] > 0 and body["zone_distance_km"] >= 0


def test_timezone_aware_pickup_is_read_as_new_york_time(client):
    local = client.post("/predict", json=TRIP).json()["duration_min"]               # 08:30 in New York
    utc = client.post("/predict", json={**TRIP, "pickup_datetime": "2025-01-15T13:30:00Z"}).json()["duration_min"]
    assert local == utc                                                              # 13:30 UTC = 08:30 EST


def test_batch_matches_single_and_is_bounded(client):
    trips = [{**TRIP, "pickup_zone": z} for z in (1, 2, 3, 4)]
    batch = client.post("/predict/batch", json={"trips": trips}).json()["duration_min"]
    single = [client.post("/predict", json=t).json()["duration_min"] for t in trips]
    assert batch == single
    assert client.post("/predict/batch", json={"trips": [TRIP] * 1001}).status_code == 422
    assert client.post("/predict/batch", json={"trips": []}).status_code == 422


def test_server_timing_header(client):
    r = client.post("/predict", json=TRIP)
    assert float(r.headers["x-process-time-ms"]) > 0


def test_one_openmp_thread_per_prediction(client, monkeypatch):
    """Checked inside the request: OpenMP limits are per thread."""
    from threadpoolctl import threadpool_info
    seen, real = [], serve.STATE["current"].model.predict

    def spy(X):
        seen.extend(i["num_threads"] for i in threadpool_info() if i["user_api"] == "openmp")
        return real(X)
    monkeypatch.setattr(serve.STATE["current"].model, "predict", spy)
    assert client.post("/predict", json=TRIP).status_code == 200
    assert seen and all(n == 1 for n in seen)


def write_pointer(version):
    Path("models/CHAMPION.tmp").write_text(version + "\n")
    Path("models/CHAMPION.tmp").rename("models/CHAMPION")      # atomic, as compare.py does


def test_hot_reload_switches_to_a_new_champion(client):
    window = [f"2024-{m:02d}" for m in range(1, 12)]
    T.train(",".join(window[:-1]), window[-1], "v1")
    assert serve.maybe_reload() is False                    # pointer unchanged: nothing to do
    write_pointer("v1")
    assert serve.maybe_reload() is True
    assert client.get("/health").json()["model_version"] == "v1"
    assert client.post("/predict", json=TRIP).json()["model_version"] == "v1"


def test_failed_reload_keeps_serving_the_old_model(client):
    write_pointer("v-does-not-exist")
    assert serve.maybe_reload() is False
    health = client.get("/health").json()
    assert health["model_version"] == "v0" and "v-does-not-exist" in health["reload_error"]
    assert client.post("/predict", json=TRIP).status_code == 200


def test_requests_are_sampled_to_parquet(client, monkeypatch):
    monkeypatch.setattr(serve, "SAMPLE", 1.0)                 # log every trip
    for _ in range(3):
        client.post("/predict", json=TRIP)
    client.post("/predict/batch", json={"trips": [TRIP] * 4})
    serve.STATE["log"].stop()                                  # flush now
    logged = pl.concat([pl.read_parquet(f) for f in Path("data/live").rglob("part-*.parquet")])
    assert logged.height == 7
    assert set(logged["model_version"]) == {"v0"} and logged["prediction"].null_count() == 0
    assert {"PULocationID", "DOLocationID", "tpep_pickup_datetime", "logged_at"} <= set(logged.columns)


def test_sampling_off_logs_nothing(client, monkeypatch):
    monkeypatch.setattr(serve, "SAMPLE", 0.0)
    client.post("/predict", json=TRIP)
    serve.STATE["log"].stop()
    assert not list(Path("data/live").rglob("part-*.parquet"))


def test_requests_are_logged_to_s3(client, monkeypatch, s3_bucket):
    monkeypatch.setattr(serve, "SAMPLE", 1.0)
    monkeypatch.setattr(serve, "LOG_TO", "s3://bsl-test/live")
    client.post("/predict", json=TRIP)
    client.post("/predict/batch", json={"trips": [TRIP] * 2})
    assert client.get("/health").json()["log_to"] == "s3"
    serve.STATE["log"].stop()                                  # flush now
    keys = [o["Key"] for o in s3_bucket.list_objects_v2(Bucket="bsl-test", Prefix="live/")["Contents"]]
    assert len(keys) == 1 and keys[0].startswith("live/date=") and keys[0].endswith(".parquet")
    logged = pl.read_parquet(io.BytesIO(s3_bucket.get_object(Bucket="bsl-test", Key=keys[0])["Body"].read()))
    assert logged.height == 3 and set(logged["model_version"]) == {"v0"}
    assert serve.STATE["log"].logged == 3 and serve.STATE["log"].dropped == 0
