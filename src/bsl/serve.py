"""Online scoring: the champion bundle behind POST /predict.

Same feature function (pickup_features), route table and to_matrix as the batch
pipeline, so a trip gets the same prediction online as in batch: no train/serve skew.
Run from a folder that holds models/:  uvicorn --app-dir src/bsl serve:app
"""
import asyncio
import os
import queue
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from threadpoolctl import ThreadpoolController

import routes
from features import pickup_features, to_matrix
from score import load_bundle

MODELS = Path("models")
NYC = ZoneInfo("America/New_York")      # TLC timestamps are naive New York local time
RELOAD_SECONDS = float(os.environ.get("BSL_RELOAD_SECONDS", "60"))
SAMPLE = float(os.environ.get("BSL_LOG_SAMPLE", "0.1"))   # share of trips logged for monitoring
LOG_DIR = Path(os.environ.get("BSL_LOG_DIR", "data/live"))
THREADS = ThreadpoolController()        # created once; limiting per call costs ~10 us
STATE = {"reload_error": None}


@dataclass(frozen=True)
class Champion:
    """Everything a prediction needs, swapped as one object."""
    version: str
    model: object
    spec: dict
    loaded_at: str


class Trip(BaseModel):
    """What a booking knows at pickup. The destination zone is part of the request."""
    pickup_datetime: datetime
    pickup_zone: int = Field(ge=1, le=265)
    dropoff_zone: int = Field(ge=1, le=265)
    vendor_id: int = Field(ge=1)
    ratecode_id: int | None = Field(default=None, ge=1, le=99)
    passenger_count: int | None = Field(default=None, ge=0, le=9)


class Prediction(BaseModel):
    duration_min: float
    model_version: str


class Batch(BaseModel):
    trips: list[Trip] = Field(min_length=1, max_length=1000)


class BatchPrediction(BaseModel):
    duration_min: list[float]
    model_version: str


class RequestLog:
    """Sampled request log for drift monitoring.
    Requests only enqueue (never block: if the queue is full the rows are counted as dropped);
    a background thread writes Parquet by day, one file per flush, renamed into place atomically."""

    def __init__(self, flush_rows=1000, flush_seconds=30, max_queue=10_000):
        self.q = queue.Queue(maxsize=max_queue)
        self.flush_rows, self.flush_seconds = flush_rows, flush_seconds
        self.logged = self.dropped = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=10)

    def add(self, frame, preds, version):
        if SAMPLE <= 0:
            return
        keep = np.random.random(len(preds)) < SAMPLE           # per trip
        if not keep.any():
            return
        rows = frame.filter(pl.Series(keep)).with_columns(
            pl.Series("prediction", np.asarray(preds)[keep], dtype=pl.Float32),
            pl.lit(version).alias("model_version"),
            pl.lit(datetime.now(timezone.utc)).alias("logged_at"),
        )
        try:
            self.q.put_nowait(rows)
        except queue.Full:
            self.dropped += rows.height

    def _run(self):
        buf, n, last = [], 0, time.monotonic()
        while not (self._stop.is_set() and self.q.empty()):
            try:
                rows = self.q.get(timeout=1)
                buf.append(rows)
                n += rows.height
            except queue.Empty:
                pass
            if buf and (n >= self.flush_rows or time.monotonic() - last >= self.flush_seconds or self._stop.is_set()):
                self._write(pl.concat(buf))
                buf, n, last = [], 0, time.monotonic()
        if buf:
            self._write(pl.concat(buf))

    def _write(self, df):
        try:
            d = LOG_DIR / f"date={datetime.now(timezone.utc).date().isoformat()}"
            d.mkdir(parents=True, exist_ok=True)
            name = f"part-{os.getpid()}-{time.time_ns()}.parquet"   # one writer per file: safe with many workers
            tmp = d / f".{name}.tmp"
            df.write_parquet(tmp)
            tmp.rename(d / name)                                     # readers never see half a file
            self.logged += df.height
        except Exception as e:                                       # logging must never take the service down
            self.dropped += df.height
            print(f"request log write failed: {e!r}", flush=True)


def load(version):
    model, spec = load_bundle(version)
    return Champion(version, model, spec, datetime.now(timezone.utc).isoformat(timespec="seconds"))


def pointer():
    return (MODELS / "CHAMPION").read_text().strip()


def maybe_reload():
    """Switch to a newly promoted champion without a restart.
    The new bundle is loaded completely before the swap; if anything fails, the old one keeps serving."""
    version = None
    try:
        version = pointer()
        if version == STATE["current"].version:
            return False
        new = load(version)
    except Exception as e:
        STATE["reload_error"] = f"{version or 'CHAMPION pointer'}: {e!r}"
        print(f"reload failed, still serving {STATE['current'].version}: {STATE['reload_error']}", flush=True)
        return False
    STATE["current"] = new               # one assignment: a request sees the old model or the new one, never a mix
    STATE["reload_error"] = None
    print(f"reloaded: now serving {version}", flush=True)
    return True


async def watch_champion():
    while True:
        await asyncio.sleep(RELOAD_SECONDS)
        await asyncio.to_thread(maybe_reload)   # loading takes seconds: keep the event loop free


def to_frame(trips):
    """Requests -> the raw TLC column names and dtypes the batch features start from."""
    def local(dt):
        return dt.astimezone(NYC).replace(tzinfo=None) if dt.tzinfo else dt
    return pl.DataFrame(
        {"tpep_pickup_datetime": [local(t.pickup_datetime) for t in trips],
         "PULocationID": [t.pickup_zone for t in trips],
         "DOLocationID": [t.dropoff_zone for t in trips],
         "VendorID": [t.vendor_id for t in trips],
         "RatecodeID": [t.ratecode_id for t in trips],
         "passenger_count": [t.passenger_count for t in trips]},
        schema={"tpep_pickup_datetime": pl.Datetime("us"), "PULocationID": pl.Int32,
                "DOLocationID": pl.Int32, "VendorID": pl.Int32,
                "RatecodeID": pl.Int64, "passenger_count": pl.Int64},
    )


def predict_frame(df, champ=None):
    champ = champ or STATE["current"]    # read once: model and spec always come from the same bundle
    spec = champ.spec
    df = pickup_features(df)
    if spec.get("route_table") is not None:
        df = routes.add(df, spec["route_table"])
    cols = spec["features"] + spec.get("derived", [])
    X = to_matrix(df, cols, spec["dtype"])
    # One OpenMP thread per prediction. sklearn would otherwise start a thread per core for every
    # request, and concurrent requests fight for the cores (measured: 43 -> 145 trips/s at 4 callers).
    # OpenMP limits are per thread, so the limit is set here, in the thread that serves the request.
    with THREADS.limit(limits=1, user_api="openmp"):
        return champ.model.predict(X)


@asynccontextmanager
async def lifespan(app):
    STATE["current"] = load(pointer())   # load once, not per request
    STATE["log"] = RequestLog()
    STATE["log"].start()
    watcher = asyncio.create_task(watch_champion())
    yield
    watcher.cancel()
    STATE["log"].stop()                  # flush what is buffered


app = FastAPI(title="batch-scoring-lab online scoring", lifespan=lifespan)


@app.middleware("http")
async def server_timing(request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["x-process-time-ms"] = f"{(time.perf_counter() - t0) * 1000:.2f}"   # server-side time only
    return response


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")         # the bare address opens the interactive API page


@app.get("/health")
def health():
    champ = STATE["current"]
    return {"status": "ok", "model_version": champ.version, "loaded_at": champ.loaded_at,
            "reload_error": STATE["reload_error"],
            "logged": STATE["log"].logged, "log_dropped": STATE["log"].dropped}


@app.post("/predict", response_model=Prediction)
def predict(trip: Trip):
    champ = STATE["current"]
    frame = to_frame([trip])
    preds = predict_frame(frame, champ)
    STATE["log"].add(frame, preds, champ.version)
    return Prediction(duration_min=round(float(preds[0]), 2), model_version=champ.version)


@app.post("/predict/batch", response_model=BatchPrediction)
def predict_batch(batch: Batch):
    """Many trips in one call: the per-request overhead is paid once."""
    champ = STATE["current"]
    frame = to_frame(batch.trips)
    preds = predict_frame(frame, champ)
    STATE["log"].add(frame, preds, champ.version)
    return BatchPrediction(duration_min=[round(float(p), 2) for p in preds], model_version=champ.version)
