"""Online scoring: the champion bundle behind POST /predict.

Same feature function (pickup_features), derived features (add_derived) and to_matrix as the batch
pipeline, so a trip gets the same prediction online as in batch: no train/serve skew.
Bookings (POST /bookings) are stored in PostgreSQL with their prediction, and the real duration is
added later (POST /bookings/{id}/outcome): live accuracy is then one SQL view (GET /accuracy).
The database is optional: without it, /predict works and only the booking endpoints answer 503.
Run from a folder that holds models/:  uvicorn --app-dir src/bsl serve:app
"""
import asyncio
import functools
import io
import os
import queue
import socket
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import sqlalchemy.exc
from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from threadpoolctl import ThreadpoolController

import db
import s3store
from features import pickup_features, to_matrix
from score import add_derived, load_bundle

MODELS = Path("models")
NYC = ZoneInfo("America/New_York")      # TLC timestamps are naive New York local time
RELOAD_SECONDS = float(os.environ.get("BSL_RELOAD_SECONDS", "60"))
SAMPLE = float(os.environ.get("BSL_LOG_SAMPLE", "0.1"))   # share of trips logged for monitoring
LOG_TO = os.environ.get("BSL_LOG_DIR", "data/live")     # a folder, or s3://bucket/prefix (on EKS)
SERVED_BY = socket.gethostname()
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
    """What a booking knows: pickup time and zone, destination zone, passengers.
    vendor_id and ratecode_id are accepted for models trained before v0.17.0; newer models ignore them."""
    pickup_datetime: datetime
    pickup_zone: int = Field(ge=1, le=265)
    dropoff_zone: int = Field(ge=1, le=265)
    passenger_count: int | None = Field(default=None, ge=0, le=9)
    vendor_id: int | None = Field(default=None, ge=1)
    ratecode_id: int | None = Field(default=None, ge=1, le=99)


class Prediction(BaseModel):
    duration_min: float
    model_version: str
    route_median_min: float | None = None          # the derived inputs behind this prediction, when the model
    route_band_median_min: float | None = None     # has them: typical duration of the route, overall and at
    zone_distance_km: float | None = None          # this time of day, and the distance between zone centres


class Booking(BaseModel):
    booking_id: uuid.UUID
    created_at: datetime
    pickup_datetime: datetime                        # New York local time
    pickup_zone: int
    dropoff_zone: int
    passenger_count: int | None
    prediction: Prediction                           # what the customer was shown
    actual_min: float | None = None                  # the real duration, once recorded


class Outcome(BaseModel):
    actual_min: float = Field(gt=0, le=600)          # minutes


class Batch(BaseModel):
    trips: list[Trip] = Field(min_length=1, max_length=1000)


class BatchPrediction(BaseModel):
    duration_min: list[float]
    model_version: str


class RequestLog:
    """Sampled request log for drift monitoring.
    Requests only enqueue (never block: if the queue is full the rows are counted as dropped);
    a background thread writes Parquet by day, one file per flush: to a folder, renamed into place
    atomically, or to S3, where an object appears whole or not at all."""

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
            day = f"date={datetime.now(timezone.utc).date().isoformat()}"
            # one writer per file: safe with many workers and many pods
            name = f"part-{socket.gethostname()}-{os.getpid()}-{time.time_ns()}.parquet"
            if s3store.is_s3(LOG_TO):
                buf = io.BytesIO()
                df.write_parquet(buf)
                bucket, prefix = s3store.split(LOG_TO)
                s3store.client().put_object(Bucket=bucket, Key=s3store.key(prefix, day, name), Body=buf.getvalue())
            else:
                d = Path(LOG_TO) / day
                d.mkdir(parents=True, exist_ok=True)
                tmp = d / f".{name}.tmp"
                df.write_parquet(tmp)
                tmp.rename(d / name)                                 # readers never see half a file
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
    return predict_derived(add_derived(pickup_features(df), champ.spec), champ)


def predict_derived(df, champ):
    spec = champ.spec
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


@app.exception_handler(db.NotConfigured)
def no_database(request, exc):
    return JSONResponse(status_code=503, content={"detail": "bookings need a database: set BSL_DATABASE_URL"})


@app.exception_handler(sqlalchemy.exc.SQLAlchemyError)
def database_error(request, exc):
    """The database failing must not look like a bug: 503, and /predict keeps working."""
    db.state["database"] = f"error: {type(exc).__name__}"
    detail = ("database schema missing: run the migrations" if isinstance(exc, sqlalchemy.exc.ProgrammingError)
              else "database unavailable")
    print(f"database error on {request.url.path}: {type(exc).__name__}", flush=True)
    return JSONResponse(status_code=503, content={"detail": detail})


@app.middleware("http")
async def server_timing(request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["x-process-time-ms"] = f"{(time.perf_counter() - t0) * 1000:.2f}"   # server-side time only
    response.headers["x-served-by"] = SERVED_BY             # the pod: shows how a Service spreads the load
    return response


PAGE = Path(__file__).with_name("booking.html")
ZONES = Path(__file__).with_name("taxi_zone_lookup.csv")   # TLC's zone lookup: LocationID, Borough, Zone


@app.get("/", include_in_schema=False)
def root():
    """The booking page: pickup, destination, time and passengers in, predicted duration out."""
    return HTMLResponse(PAGE.read_text())


@functools.lru_cache(maxsize=1)
def zone_names():
    df = pl.read_csv(ZONES).filter(pl.col("LocationID").is_between(1, 263))   # 264, 265: unknown, outside NYC
    return [{"id": r["LocationID"], "borough": r["Borough"], "zone": r["Zone"]} for r in df.iter_rows(named=True)]


@app.get("/zones")
def zones():
    """Zones a booking can choose, by name and borough."""
    return zone_names()


@app.get("/health")
def health():
    champ = STATE["current"]
    # "database" is the last state seen, not a live check: health probes must not depend on the database
    return {"status": "ok", "model_version": champ.version, "loaded_at": champ.loaded_at,
            "reload_error": STATE["reload_error"], "database": db.state["database"],
            "logged": STATE["log"].logged, "log_dropped": STATE["log"].dropped,
            "log_to": "s3" if s3store.is_s3(LOG_TO) else "folder"}


def estimate(trip, log=True):
    champ = STATE["current"]
    frame = to_frame([trip])
    derived = add_derived(pickup_features(frame), champ.spec)
    preds = predict_derived(derived, champ)
    if log:
        STATE["log"].add(frame, preds, champ.version)

    def used(col):
        v = derived[col][0] if col in derived.columns else None
        return None if v is None else round(float(v), 2)

    return Prediction(duration_min=round(float(preds[0]), 2), model_version=champ.version,
                      route_median_min=used("route_median"), route_band_median_min=used("route_band_median"),
                      zone_distance_km=used("zone_distance_km"))


@app.post("/predict", response_model=Prediction)
def predict(trip: Trip):
    return estimate(trip)


def local_time(dt):
    return dt.astimezone(NYC).replace(tzinfo=None) if dt.tzinfo else dt


def as_booking(row):
    return Booking(booking_id=row["id"], created_at=row["created_at"], pickup_datetime=row["pickup_at"],
                   pickup_zone=row["pickup_zone"], dropoff_zone=row["dropoff_zone"],
                   passenger_count=row["passengers"], actual_min=row["actual_min"],
                   prediction=Prediction(duration_min=row["predicted_min"], model_version=row["model_version"],
                                         route_median_min=row["route_median_min"],
                                         route_band_median_min=row["route_band_median_min"],
                                         zone_distance_km=row["zone_distance_km"]))


@app.post("/bookings", response_model=Booking, status_code=201)
def create_booking(trip: Trip, response: Response,
                   idempotency_key: str | None = Header(default=None, min_length=8, max_length=100)):
    """Book a trip: the booking and its prediction are saved in one transaction, before the answer.
    Sending the same Idempotency-Key again returns the first booking (200) instead of a duplicate;
    the same key with a different trip is refused (409)."""
    key = idempotency_key or str(uuid.uuid4())
    pred = estimate(trip, log=False)
    row = {"pickup_at": local_time(trip.pickup_datetime), "pickup_zone": trip.pickup_zone,
           "dropoff_zone": trip.dropoff_zone, "passengers": trip.passenger_count}
    with db.engine().begin() as conn:                       # one transaction: both rows or neither
        booking_id = db.create_booking(conn, key, row, {
            "model_version": pred.model_version, "predicted_min": pred.duration_min,
            "route_median_min": pred.route_median_min, "route_band_median_min": pred.route_band_median_min,
            "zone_distance_km": pred.zone_distance_km})
        saved = db.get_booking(conn, booking_id=booking_id) if booking_id else db.get_booking(conn, key=key)
    db.state["database"] = "ok"
    if booking_id is None:                                   # this key was used before
        if any(saved[k] != v for k, v in row.items()):
            raise HTTPException(409, "this Idempotency-Key was used for a different trip")
        response.status_code = 200
    else:
        STATE["log"].add(to_frame([trip]), [pred.duration_min], pred.model_version)
    return as_booking(saved)


@app.get("/bookings/{booking_id}", response_model=Booking)
def read_booking(booking_id: uuid.UUID):
    with db.engine().connect() as conn:
        saved = db.get_booking(conn, booking_id=booking_id)
    db.state["database"] = "ok"
    if saved is None:
        raise HTTPException(404, "no such booking")
    return as_booking(saved)


@app.post("/bookings/{booking_id}/outcome", response_model=Booking)
def record_outcome(booking_id: uuid.UUID, outcome: Outcome):
    """The real duration, once the trip is over. Recording it again replaces it."""
    with db.engine().begin() as conn:
        if not db.record_outcome(conn, booking_id, outcome.actual_min):
            raise HTTPException(404, "no such booking")
        saved = db.get_booking(conn, booking_id=booking_id)
    db.state["database"] = "ok"
    return as_booking(saved)


@app.get("/accuracy")
def accuracy(since: date | None = None):
    """Live accuracy: MAE and bias in minutes, by pickup day and model, over bookings with a known outcome."""
    with db.engine().connect() as conn:
        rows = db.accuracy(conn, since)
    db.state["database"] = "ok"
    return rows


@app.post("/predict/batch", response_model=BatchPrediction)
def predict_batch(batch: Batch):
    """Many trips in one call: the per-request overhead is paid once."""
    champ = STATE["current"]
    frame = to_frame(batch.trips)
    preds = predict_frame(frame, champ)
    STATE["log"].add(frame, preds, champ.version)
    return BatchPrediction(duration_min=[round(float(p), 2) for p in preds], model_version=champ.version)
