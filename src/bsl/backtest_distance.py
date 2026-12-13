"""Backtest: does the zone-centre distance add anything to the route-median model?

Trains the production setup (absolute error + route median) with and without zone_distance_km,
on the same training sample, and scores the same validation sample. MAE is reported overall and
split by whether the trip's route has a median: rare routes are where a distance should help most.
Run from the repo with data/ in place.  Usage: python src/bsl/backtest_distance.py [valid_ym]
"""
import sys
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

FEAT = Path("data/features")
FEATURES = CAT + NUM
EVAL_SAMPLE = 1_000_000            # MAE to about +-0.01 min


def read(ym, n):
    df = pl.read_parquet(FEAT / f"ym={ym}" / "part-0.parquet", columns=FEATURES + [TARGET])
    return df.sample(n, seed=SEED) if df.height > n else df


def main(valid="2026-10"):
    months = window(valid)
    for m in months + [valid]:
        download(m)
        build(m)
    table, centres = routes.build_table(months), zones.table()       # training window only
    prep = lambda df: zones.add(routes.add(df, table), centres)
    tr = prep(pl.concat([read(m, SAMPLE // len(months)) for m in months]))
    va = prep(read(valid, EVAL_SAMPLE))
    y = va[TARGET].to_numpy()
    rare = va[routes.COLUMN].is_null().to_numpy()
    print(f"{valid}: {len(y):,} trips scored | {rare.mean():.1%} on rare routes (no median) | "
          f"{va[zones.COLUMN].is_null().mean():.1%} with no distance (unknown zone)", flush=True)

    runs = [("route median (production)", [routes.COLUMN]),
            ("route median + zone distance", [routes.COLUMN, zones.COLUMN]),
            ("zone distance, no route median", [zones.COLUMN])]
    print(f"{'model':<32}{'MAE':>7}{'common routes':>15}{'rare routes':>13}{'gain':>8}")
    base = None
    for name, extra in runs:
        model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, random_state=SEED)
        model.fit(to_matrix(tr, FEATURES + extra), tr[TARGET].to_numpy())
        err = np.abs(model.predict(to_matrix(va, FEATURES + extra)) - y)
        mae = float(err.mean())
        gain = "-" if base is None else f"{(base - mae) / base:+.1%}"
        base = mae if base is None else base
        print(f"{name:<32}{mae:>7.3f}{err[~rare].mean():>15.3f}{err[rare].mean():>13.3f}{gain:>8}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:2])
