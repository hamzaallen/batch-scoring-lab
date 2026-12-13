"""Straight-line distance between the pickup and dropoff zone centres, a derived feature.
Known at booking (the destination zone is part of the request), static reference data:
src/bsl/zone_centroids.csv, made by scripts/zone_centroids.py from the TLC zone shapefile."""
from pathlib import Path

import numpy as np
import polars as pl

FILE = "zone_centroids.csv"                 # also the name of the copy shipped in each bundle
CENTROIDS = Path(__file__).with_name(FILE)
COLUMN = "zone_distance_km"


def table(path=CENTROIDS):
    return pl.read_csv(path, schema={"LocationID": pl.Int32, "x_km": pl.Float64, "y_km": pl.Float64})


def add(df, centres=None):
    """Attach zone_distance_km; a zone with no centre (264, 265, ...) gives null. Row order kept.
    An array lookup by zone ID, not two joins: far cheaper per online request."""
    t = table() if centres is None else centres
    pu, do = _ids(df["PULocationID"]), _ids(df["DOLocationID"])
    ids = t["LocationID"].to_numpy()
    size = int(max(ids.max(), pu.max(initial=0), do.max(initial=0))) + 1
    x, y = np.full(size, np.nan), np.full(size, np.nan)                  # NaN: zone with no centre
    x[ids], y[ids] = t["x_km"].to_numpy(), t["y_km"].to_numpy()
    dist = np.hypot(x[pu] - x[do], y[pu] - y[do]).astype(np.float32)
    return df.with_columns(pl.Series(COLUMN, dist, nan_to_null=True))


def _ids(s):
    """Zone IDs as array indices; a missing ID becomes 0, which has no centre."""
    s = s.fill_null(0) if s.null_count() else s                         # skip the copy when nothing is null
    return np.clip(s.to_numpy().astype(np.int64), 0, None)
