"""Backtest: more derived features from the data the pipeline already has (no new sources).

On top of production (route median + zone distance), adds one step at a time, each kept in the next:
  1. route median by time band (weekday/weekend x 5 parts of the day): the same route is slower at rush hour
  2. pickup-zone and dropoff-zone medians: typical durations by zone, a fallback for rare routes
  3. US federal holiday flag (observed dates, computed by rule)
Lookups use the training window only, sampled as the route median is. A step is worth adopting if it
lowers MAE against the step before it in every month tested.
Run from the repo with data/ in place.  Usage: python src/bsl/backtest_derived.py [valid_ym]
"""
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor

import routes
import zones
from cycle import window
from features import CAT, NUM, TARGET, build, to_matrix
from ingest import download
from train import SAMPLE, SEED

FEAT, RAW = Path("data/features"), Path("data/raw")
FEATURES = CAT + NUM
EVAL_SAMPLE = 1_000_000            # MAE to about +-0.01 min
ROUTE = routes.ROUTE


def time_band():
    """10 bands: weekday/weekend x night 0-5, morning rush 6-9, midday 10-15, evening rush 16-19, late 20-23."""
    h = pl.col("pickup_hour")
    part = pl.when(h < 6).then(0).when(h < 10).then(1).when(h < 16).then(2).when(h < 20).then(3).otherwise(4)
    return (part + pl.when(pl.col("pickup_dow") >= 6).then(5).otherwise(0)).cast(pl.Int8).alias("time_band")


def nth_weekday(y, m, weekday, n):
    """n-th given weekday (Monday=0) of a month; n=-1 for the last one."""
    if n > 0:
        d = date(y, m, 1)
        return d + timedelta((weekday - d.weekday()) % 7 + 7 * (n - 1))
    d = (date(y, m + 1, 1) if m < 12 else date(y + 1, 1, 1)) - timedelta(1)
    return d - timedelta((d.weekday() - weekday) % 7)


def observed(d):
    return d - timedelta(1) if d.weekday() == 5 else d + timedelta(1) if d.weekday() == 6 else d


def us_holidays(y):
    fixed = [f(date(y, m, d)) for m, d in [(1, 1), (6, 19), (7, 4), (11, 11), (12, 25)]
             for f in (lambda d: d, observed)]                   # traffic follows the day itself too
    return fixed + [nth_weekday(y, 1, 0, 3), nth_weekday(y, 2, 0, 3), nth_weekday(y, 5, 0, -1),   # MLK, Presidents, Memorial
                    nth_weekday(y, 9, 0, 1), nth_weekday(y, 10, 0, 2), nth_weekday(y, 11, 3, 4)]  # Labor, Columbus, Thanksgiving


HOLIDAYS = sorted(d for y in range(2015, 2036) for d in us_holidays(y))


def read(ym, n):
    """A sample of a month's features, with its time band and holiday flag (the date comes from raw via row_id)."""
    df = pl.read_parquet(FEAT / f"ym={ym}" / "part-0.parquet", columns=["row_id"] + FEATURES + [TARGET])
    df = df.sample(n, seed=SEED) if df.height > n else df
    day = (pl.read_parquet(RAW / f"ym={ym}" / "part-0.parquet", columns=["tpep_pickup_datetime"])
             .with_row_index("row_id")
             .select("row_id", pl.col("tpep_pickup_datetime").dt.date().is_in(HOLIDAYS).cast(pl.Int8).alias("holiday")))
    return df.join(day, on="row_id", how="left").with_columns(time_band()).drop("row_id")


def lookups(months):
    """Median duration by (route, time band), by pickup zone and by dropoff zone, from the training window."""
    parts = []
    for m in months:
        df = pl.read_parquet(FEAT / f"ym={m}" / "part-0.parquet", columns=ROUTE + ["pickup_hour", "pickup_dow", TARGET])
        parts.append(df.sample(min(routes.PER_MONTH, df.height), seed=SEED))
    s = pl.concat(parts).with_columns(time_band()).drop("pickup_hour", "pickup_dow")
    del parts

    def med(keys, name):
        return (s.group_by(keys).agg(pl.col(TARGET).median().cast(pl.Float32).alias(name), n=pl.len())
                 .filter(pl.col("n") >= routes.MIN_TRIPS).drop("n"))

    return [(ROUTE + ["time_band"], med(ROUTE + ["time_band"], "route_band_median")),
            (["PULocationID"], med(["PULocationID"], "pu_zone_median")),
            (["DOLocationID"], med(["DOLocationID"], "do_zone_median"))]


def main(valid="2026-10"):
    months = window(valid)
    for m in months + [valid]:
        download(m)
        build(m)
    rtable, centres, tables = routes.build_table(months), zones.table(), lookups(months)

    def prep(df):
        df = zones.add(routes.add(df, rtable), centres)
        for keys, t in tables:
            df = df.join(t, on=keys, how="left", maintain_order="left")
        return df

    tr = prep(pl.concat([read(m, SAMPLE // len(months)) for m in months]))
    va = prep(read(valid, EVAL_SAMPLE))
    y = va[TARGET].to_numpy()
    rare = va[routes.COLUMN].is_null().to_numpy()
    hol = va["holiday"].fill_null(0).to_numpy() == 1
    print(f"{valid}: {len(y):,} trips | {rare.mean():.1%} on rare routes | "
          f"{va['route_band_median'].is_null().mean():.1%} without a route-band median | "
          f"{hol.mean():.1%} on holidays", flush=True)

    prod = [routes.COLUMN, zones.COLUMN]
    steps = [("production (route + distance)", prod),
             ("+ route median by time band", prod + ["route_band_median"]),
             ("+ pickup/dropoff zone medians", prod + ["route_band_median", "pu_zone_median", "do_zone_median"]),
             ("+ holiday flag", prod + ["route_band_median", "pu_zone_median", "do_zone_median", "holiday"])]
    print(f"{'model':<32}{'MAE':>7}{'common':>8}{'rare':>7}{'holiday':>9}{'vs prev':>9}{'vs prod':>9}")
    first = prev = None
    for name, extra in steps:
        model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, random_state=SEED)
        model.fit(to_matrix(tr, FEATURES + extra), tr[TARGET].to_numpy())
        err = np.abs(model.predict(to_matrix(va, FEATURES + extra)) - y)
        mae = float(err.mean())
        h = f"{err[hol].mean():.3f}" if hol.any() else "-"
        vs = lambda b: "-" if b is None else f"{(b - mae) / b:+.1%}"
        print(f"{name:<32}{mae:>7.3f}{err[~rare].mean():>8.3f}{err[rare].mean():>7.3f}{h:>9}{vs(prev):>9}{vs(first):>9}", flush=True)
        first, prev = first or mae, mae


if __name__ == "__main__":
    main(*sys.argv[1:2])
