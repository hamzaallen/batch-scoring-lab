"""Route-level typical duration, a derived feature.
Built from the training window only and shipped in the model bundle as routes.parquet,
so training and scoring use the same lookup table."""
from pathlib import Path
import polars as pl

from features import TARGET

FEAT = Path("data/features")
ROUTE = ["PULocationID", "DOLocationID"]
COLUMN = "route_median"
MIN_TRIPS = 30                      # rarer routes get no median: too noisy
PER_MONTH, SEED = 1_000_000, 42     # sample per month: a full year of medians does not fit in memory


def build_table(months):
    parts = []
    for m in months:
        df = pl.read_parquet(FEAT / f"ym={m}" / "part-0.parquet", columns=ROUTE + [TARGET])
        parts.append(df.sample(min(PER_MONTH, df.height), seed=SEED))
    return (pl.concat(parts).group_by(ROUTE)
              .agg(pl.col(TARGET).median().cast(pl.Float32).alias(COLUMN), n=pl.len())
              .filter(pl.col("n") >= MIN_TRIPS).drop("n").sort(ROUTE))


def add(df, table):
    """Attach route_median; unknown routes get null, which the model reads as NaN."""
    return df.join(table, on=ROUTE, how="left", maintain_order="left")   # row order matters online
