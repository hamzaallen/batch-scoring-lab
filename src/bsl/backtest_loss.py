"""Backtest: does training on absolute error, or adding a route-duration feature, beat the champion?
Run from a production snapshot (as slices.py). Usage: python backtest_loss.py [valid_ym]"""
import sys
from pathlib import Path
import joblib, numpy as np, polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor

from cycle import window
from ingest import download
from features import build, CAT, NUM, TARGET, to_matrix
from train import SAMPLE, SEED

FEAT, MODELS = Path("data/features"), Path("models")
FEATURES = CAT + NUM
ROUTE = ["PULocationID", "DOLocationID"]
EVAL_SAMPLE = 1_000_000            # MAE to about +-0.01 min, far below the 2% gate
MIN_TRIPS = 30                      # rarer routes get no median: too noisy, and leak their own target


def read(ym, n=None):
    df = pl.read_parquet(FEAT / f"ym={ym}" / "part-0.parquet", columns=FEATURES + [TARGET])
    return df.sample(n, seed=SEED) if n and df.height > n else df


ROUTE_SAMPLE = 1_000_000            # trips per month: a full year of medians does not fit in memory


def route_medians(months):
    parts = []
    for m in months:
        df = pl.read_parquet(FEAT / f"ym={m}" / "part-0.parquet", columns=ROUTE + [TARGET])
        parts.append(df.sample(min(ROUTE_SAMPLE, df.height), seed=SEED))
    return (pl.concat(parts).group_by(ROUTE)
              .agg(route_median=pl.col(TARGET).median(), n=pl.len())
              .filter(pl.col("n") >= MIN_TRIPS).drop("n"))


def report(name, p, y, base=None):
    mae, bias = float(np.abs(p - y).mean()), float((p - y).mean())
    gain = "" if base is None else f" | gain vs champion {(base - mae) / base:+.1%}"
    print(f"{name:<32} MAE {mae:.3f} | bias {bias:+.3f}{gain}", flush=True)
    return mae


def main(valid="2026-10"):
    months = window(valid)
    for m in months + [valid]:
        download(m)
        build(m)
    tr = pl.concat([read(m, SAMPLE // len(months)) for m in months])
    va = read(valid, EVAL_SAMPLE)    # one sample for the champion and every challenger
    y = va[TARGET].to_numpy()

    champ = (MODELS / "CHAMPION").read_text().strip()
    base = report(f"champion {champ}", joblib.load(MODELS / champ / "model.joblib").predict(to_matrix(va, FEATURES)), y)

    routes = route_medians(months)
    tr, va = tr.join(routes, on=ROUTE, how="left"), va.join(routes, on=ROUTE, how="left")   # one copy each
    print(f"route medians: {routes.height} routes, {va['route_median'].is_null().mean():.1%} of {valid} trips not covered")

    runs = [("squared error", tr, va, FEATURES, "squared_error"),
            ("absolute error", tr, va, FEATURES, "absolute_error"),
            ("absolute error + route median", tr, va, FEATURES + ["route_median"], "absolute_error")]
    for name, a, b, feats, loss in runs:
        model = HistGradientBoostingRegressor(loss=loss, max_iter=200, random_state=SEED)
        model.fit(to_matrix(a, feats), a[TARGET].to_numpy())
        report(name, model.predict(to_matrix(b, feats)), b[TARGET].to_numpy(), base)


if __name__ == "__main__":
    main(*sys.argv[1:])
