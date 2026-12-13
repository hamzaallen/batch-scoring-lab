"""Route-level typical duration, two derived features: overall and by time band.
Built from the training window only and shipped in the model bundle (routes.parquet,
route_bands.parquet), so training and scoring use the same lookup tables.
Lookups go through a sorted integer key, not a join: a join hashes the whole table on every
call, measured at about 0.7 ms (routes) and 3 ms (route bands) per online request."""
from pathlib import Path

import numpy as np
import polars as pl

from features import TARGET

FEAT = Path("data/features")
ROUTE = ["PULocationID", "DOLocationID"]
COLUMN = "route_median"
BAND_COLUMN, BAND_FILE = "route_band_median", "route_bands.parquet"
MIN_TRIPS = 30                      # rarer routes get no median: too noisy
PER_MONTH, SEED = 1_000_000, 42     # sample per month: a full year of medians does not fit in memory
PART = np.array([0] * 6 + [1] * 4 + [2] * 6 + [3] * 4 + [4] * 4)   # hour -> part of the day, as in time_band()


def time_band():
    """10 bands: weekday/weekend x night 0-5, morning rush 6-9, midday 10-15, evening rush 16-19, late 20-23."""
    h = pl.col("pickup_hour")
    part = pl.when(h < 6).then(0).when(h < 10).then(1).when(h < 16).then(2).when(h < 20).then(3).otherwise(4)
    return (part + pl.when(pl.col("pickup_dow") >= 6).then(5).otherwise(0)).cast(pl.Int8).alias("time_band")


def _sample(months, columns):
    parts = []
    for m in months:
        df = pl.read_parquet(FEAT / f"ym={m}" / "part-0.parquet", columns=columns)
        parts.append(df.sample(min(PER_MONTH, df.height), seed=SEED))
    return pl.concat(parts)


def _medians(s, keys, name):
    return (s.group_by(keys).agg(pl.col(TARGET).median().cast(pl.Float32).alias(name), n=pl.len())
              .filter(pl.col("n") >= MIN_TRIPS).drop("n"))


def _ids(s):
    return (s.fill_null(-1) if s.null_count() else s).to_numpy().astype(np.int64)   # -1 never matches


def _key(pu, do, band=None):
    k = pu.astype(np.int64) * 1000 + do                  # zone IDs are below 1000
    return k if band is None else k * 10 + band


def keyed(table):
    """The table with an integer key packing (pickup, dropoff[, band]), sorted by it. Idempotent,
    so bundles saved before the key existed still load."""
    if "key" in table.columns:
        return table
    band = table["time_band"].to_numpy() if "time_band" in table.columns else None
    k = _key(table["PULocationID"].to_numpy(), table["DOLocationID"].to_numpy(), band)
    return table.with_columns(pl.Series("key", k)).sort("key")


def _lookup(table, column, k):
    tk = table["key"].to_numpy()
    if len(tk) == 0:
        return pl.Series(column, np.full(len(k), np.nan, dtype=np.float32), nan_to_null=True)
    i = np.clip(np.searchsorted(tk, k), 0, len(tk) - 1)
    v = np.where(tk[i] == k, table[column].to_numpy()[i], np.nan).astype(np.float32)
    return pl.Series(column, v, nan_to_null=True)


def build_table(months):
    return keyed(_medians(_sample(months, ROUTE + [TARGET]), ROUTE, COLUMN))


def build_tables(months):
    """Route medians overall and by time band, from one sample of the training window."""
    s = _sample(months, ROUTE + ["pickup_hour", "pickup_dow", TARGET]).with_columns(time_band())
    return keyed(_medians(s, ROUTE, COLUMN)), keyed(_medians(s, ROUTE + ["time_band"], BAND_COLUMN))


def add(df, table):
    """Attach route_median; unknown routes get null, which the model reads as NaN. Row order kept."""
    k = _key(_ids(df["PULocationID"]), _ids(df["DOLocationID"]))
    return df.with_columns(_lookup(keyed(table), COLUMN, k))


def add_band(df, table):
    """Attach route_band_median for the trip's own time band; an unseen (route, band) gets null."""
    band = PART[df["pickup_hour"].to_numpy()] + 5 * (df["pickup_dow"].to_numpy() >= 6)
    k = _key(_ids(df["PULocationID"]), _ids(df["DOLocationID"]), band)
    return df.with_columns(_lookup(keyed(table), BAND_COLUMN, k))
