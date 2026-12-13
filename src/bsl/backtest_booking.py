"""Backtest: what does the model lose when it only uses what a booking knows?

RatecodeID is "the final rate code in effect at the end of the trip" (TLC data dictionary), and VendorID
is the taxi's meter provider, known only once a cab is assigned. The production design trains on both.
  1. production design, every input known (what the backtests so far measured)
  2. the same model, called without a rate code (what the API sees when a booking cannot know it)
  3. retrained without RatecodeID
  4. retrained without RatecodeID and VendorID: the honest booking-time model
  5. row 4 plus a synthetic rate code from a zone rule, used in training and serving alike
  6. the production model as a booking app could call it: no rate code, vendor guessed (most common)
The zone rule: dropoff at Newark Airport (zone 1) -> Newark rate, JFK (zone 132) at either end -> JFK
rate, else standard. It ignores that the JFK flat fare only applies to Manhattan; as it is used in
training too, that costs accuracy, not consistency.
MAE is reported overall and on trips with a non-standard rate code (airports, negotiated fares).
Run from the repo with data/ in place.  Usage: python src/bsl/backtest_booking.py [valid_ym]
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
from score import add_derived
from train import SAMPLE, SEED

FEAT = Path("data/features")
FEATURES = CAT + NUM
DERIVED = [routes.COLUMN, zones.COLUMN, routes.BAND_COLUMN]   # the production design, in production order
EVAL_SAMPLE = 1_000_000            # MAE to about +-0.01 min
JFK, NEWARK = 132, 1


def rate_from_zones(df):
    """A rate code known at booking: computed from the zones, never read from the trip record."""
    pu, do = pl.col("PULocationID"), pl.col("DOLocationID")
    return df.with_columns(pl.when(do == NEWARK).then(3).when((pu == JFK) | (do == JFK)).then(2).otherwise(1)
                             .cast(pl.Int8).alias("rate_from_zones"))


def read(ym, n):
    df = pl.read_parquet(FEAT / f"ym={ym}" / "part-0.parquet", columns=FEATURES + [TARGET])
    return df.sample(n, seed=SEED) if df.height > n else df


def main(valid="2026-10"):
    months = window(valid)
    for m in months + [valid]:
        download(m)
        build(m)
    table, bands = routes.build_tables(months)                     # training window only, as in train.py
    tables = {"route_table": table, "zone_table": zones.table(), "route_band_table": bands}
    tr = rate_from_zones(add_derived(pl.concat([read(m, SAMPLE // len(months)) for m in months]), tables))
    va = rate_from_zones(add_derived(read(valid, EVAL_SAMPLE), tables))
    y = va[TARGET].to_numpy()
    rate = va["RatecodeID"]
    special = (rate.is_not_null() & (rate != 1)).to_numpy()
    print(f"{valid}: {len(y):,} trips | {special.mean():.1%} with a non-standard rate code | "
          f"{rate.is_null().mean():.1%} with none recorded", flush=True)

    def fit(cols):
        model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, random_state=SEED)
        return model.fit(to_matrix(tr, cols), tr[TARGET].to_numpy())

    full = FEATURES + DERIVED
    no_rate = [c for c in full if c != "RatecodeID"]
    no_rate_vendor = [c for c in no_rate if c != "VendorID"]
    with_rule = no_rate_vendor + ["rate_from_zones"]
    m_full = fit(full)
    unsent = va.with_columns(pl.lit(None, dtype=rate.dtype).alias("RatecodeID"))
    guessed = unsent.with_columns(pl.lit(tr["VendorID"].mode()[0], dtype=va["VendorID"].dtype).alias("VendorID"))
    runs = [("1. production, all inputs known", lambda: m_full, va, full),
            ("2. same model, no rate code sent", lambda: m_full, unsent, full),
            ("3. retrained without rate code", lambda: fit(no_rate), va, no_rate),
            ("4. ... and without vendor", lambda: fit(no_rate_vendor), va, no_rate_vendor),
            ("5. row 4 + rate code from zones", lambda: fit(with_rule), va, with_rule),
            ("6. same as 1, rate unsent, vendor guessed", lambda: m_full, guessed, full)]
    results = []
    for name, model, data, cols in runs:
        err = np.abs(model().predict(to_matrix(data, cols)) - y)
        results.append((name, float(err.mean()), float(err[special].mean())))
    mae1, mae4 = results[0][1], results[3][1]
    vs = lambda a, b: f"{(a - b) / b:+.1%}"
    print(f"{'model':<43}{'MAE':>7}{'non-standard rate':>19}{'vs 1':>8}{'vs 4':>8}")
    for i, (name, mae, sp) in enumerate(results):
        print(f"{name:<43}{mae:>7.3f}{sp:>19.3f}{'-' if i == 0 else vs(mae, mae1):>8}{'-' if i == 3 else vs(mae, mae4):>8}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
