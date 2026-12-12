"""Slice analysis: where does the champion's error come from, and did the mix of trips shift?

Run it from a snapshot of the production state: the working directory must hold models/ and data/.
Usage: python slices.py [version|champion] [month_a] [month_b]
"""
import sys
from pathlib import Path
import polars as pl

from ingest import download
from features import build, TARGET
from score import run as score

FEAT, OUT, MODELS = Path("data/features"), Path("data/output"), Path("models")


def scored(version, ym):
    download(ym)
    build(ym)
    score(version, [ym])
    f = pl.read_parquet(FEAT / f"ym={ym}" / "part-0.parquet",
                        columns=["row_id", TARGET, "passenger_count_missing", "VendorID"])
    p = pl.read_parquet(OUT / f"model={version}" / f"ym={ym}" / "part-0.parquet",
                        columns=["row_id", "prediction"])
    return f.join(p, on="row_id").with_columns(
        err=(pl.col("prediction") - pl.col(TARGET)).abs(),
        missing=pl.col("passenger_count_missing") == 1,
    )


def by(df, col):
    return (df.group_by(col).agg(rows=pl.len(), mae=pl.col("err").mean())
              .with_columns(share=pl.col("rows") / pl.col("rows").sum()).sort(col))


def main(version="champion", a="2025-10", b="2026-10"):
    if version == "champion":
        version = (MODELS / "CHAMPION").read_text().strip()
    da, db = scored(version, a), scored(version, b)
    pl.Config.set_tbl_cols(12)
    for col in ["missing", "VendorID"]:
        print(f"\n=== {version}: MAE by {col}, {a} vs {b} ===")
        print(by(da, col).join(by(db, col), on=col, how="full", coalesce=True, suffix=f"_{b}"))

    old, new = by(da, "missing"), by(db, "missing")
    mix = old.join(new, on="missing", suffix="_new")
    at_old_mix = float((mix["share"] * mix["mae_new"]).sum())
    print(f"\nMAE {a}: {da['err'].mean():.3f}   MAE {b}: {db['err'].mean():.3f}")
    print(f"MAE {b} if missing values were as common as in {a}: {at_old_mix:.3f}")
    print(f"Close to {a}: the mix shift explains the decay. Close to {b}: errors grew inside each group.")


if __name__ == "__main__":
    main(*sys.argv[1:])
