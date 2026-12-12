from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import features as F
import serve
import train as T
from test_cycle_e2e import fake_download

TRIP = {"pickup_datetime": "2025-01-15T08:30:00", "pickup_zone": 2, "dropoff_zone": 3,
        "vendor_id": 2, "ratecode_id": 1, "passenger_count": 1}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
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
    assert client.get("/health").json() == {"status": "ok", "model_version": "v0"}


def test_invalid_request_is_rejected(client):
    assert client.post("/predict", json={**TRIP, "pickup_zone": 999}).status_code == 422
    assert client.post("/predict", json={k: v for k, v in TRIP.items() if k != "dropoff_zone"}).status_code == 422


def test_missing_optional_fields_are_allowed(client):
    r = client.post("/predict", json={**TRIP, "ratecode_id": None, "passenger_count": None})
    assert r.status_code == 200
