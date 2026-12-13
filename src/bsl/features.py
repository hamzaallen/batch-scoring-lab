import sys
from pathlib import Path
import polars as pl

RAW = Path("data/raw")
FEAT = Path("data/features")

CAT = ["PULocationID", "DOLocationID", "VendorID", "RatecodeID"]
NUM = ["passenger_count", "passenger_count_missing", "pickup_hour", "pickup_dow", "pickup_month"]
# Model inputs: what a booking knows. VendorID (known once a cab is assigned) and RatecodeID ("the final
# rate code in effect at the end of the trip") stay in the feature files for the data contract and drift.
BOOKING = ["PULocationID", "DOLocationID", *NUM]
TARGET = "duration_min"


def pickup_features(frame):
    """Features known at pickup, from tpep_pickup_datetime and passenger_count.
    Shared by batch build() and online serving: one code path, so no train/serve skew."""
    pickup = pl.col("tpep_pickup_datetime")
    return frame.with_columns(
        pickup.dt.hour().alias("pickup_hour"),
        pickup.dt.weekday().alias("pickup_dow"),
        pickup.dt.month().alias("pickup_month"),
        pl.col("passenger_count").is_null().cast(pl.Int8)
          .alias("passenger_count_missing"),       # explicit mask, no silent fill
    )


def build(ym: str) -> Path:
    src = RAW / f"ym={ym}" / "part-0.parquet"
    out = FEAT / f"ym={ym}" / "part-0.parquet"
    if out.exists():
        print(f"skip {ym}")
        return out
    out.parent.mkdir(parents=True, exist_ok=True)

    pickup = pl.col("tpep_pickup_datetime")
    dropoff = pl.col("tpep_dropoff_datetime")

    df = (
        pl.scan_parquet(src)
        .with_row_index("row_id")                  # position in raw file: join key back
        .filter(pickup.dt.strftime("%Y-%m") == ym) # drop rows from the wrong month
        .with_columns(((dropoff - pickup).dt.total_seconds() / 60).alias(TARGET))
        .pipe(pickup_features)                     # same code path as online serving
        .filter(pl.col(TARGET).is_between(1, 120)) # drop broken trips
        .select(["row_id", *CAT, *NUM, TARGET])
        .collect()
    )

    tmp = out.with_suffix(".tmp")
    df.write_parquet(tmp)
    tmp.rename(out)                                # atomic commit
    print(f"ok {ym}: {df.height:,} rows")
    return out

def to_matrix(df: pl.DataFrame, features: list[str], dtype: str = "float32"):
    """Single conversion path used by BOTH training and scoring."""
    return df.select(features).to_numpy().astype(dtype)

if __name__ == "__main__":
    for ym in sys.argv[1:]:
        build(ym)