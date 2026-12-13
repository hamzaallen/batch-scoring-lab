"""Straight-line distance between the pickup and dropoff zone centres, a derived feature.
Known at booking (the destination zone is part of the request), static reference data:
src/bsl/zone_centroids.csv, made by scripts/zone_centroids.py from the TLC zone shapefile."""
from pathlib import Path

import polars as pl

CENTROIDS = Path(__file__).with_name("zone_centroids.csv")
COLUMN = "zone_distance_km"


def table():
    return pl.read_csv(CENTROIDS, schema={"LocationID": pl.Int32, "x_km": pl.Float64, "y_km": pl.Float64})


def add(df, centres=None):
    """Attach zone_distance_km; a zone with no centre (264, 265, ...) gives null. Row order kept."""
    t = table() if centres is None else centres
    ends = []
    for col, p in (("PULocationID", "_p"), ("DOLocationID", "_d")):
        ends.append(t.select(pl.col("LocationID").cast(df.schema[col]).alias(col),
                             pl.col("x_km").alias(f"{p}x"), pl.col("y_km").alias(f"{p}y")))
    out = (df.join(ends[0], on="PULocationID", how="left", maintain_order="left")
             .join(ends[1], on="DOLocationID", how="left", maintain_order="left"))
    dist = ((pl.col("_px") - pl.col("_dx")) ** 2 + (pl.col("_py") - pl.col("_dy")) ** 2).sqrt()
    return out.with_columns(dist.cast(pl.Float32).alias(COLUMN)).drop("_px", "_py", "_dx", "_dy")
