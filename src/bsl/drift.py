import json, sys
from pathlib import Path
import numpy as np, polars as pl, yaml

from features import CAT, NUM, TARGET

FEAT, OUT = Path("data/features"), Path("data/output")
REPORTS, MODELS = Path("data/reports"), Path("models")
SAMPLE, SEED, EPS = 500_000, 42, 1e-6
CALENDAR = {"pickup_month"}   # one value per month: PSI between months is meaningless


def drift_columns(features):
    return [c for c in features if c not in CALENDAR]


def psi(r, c):
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_counts(ref_values, ref_counts, cur_values, cur_counts):
    """PSI from two frequency tables: the values seen and how often each occurs."""
    cats = np.union1d(ref_values, cur_values)
    r, c = np.zeros(len(cats)), np.zeros(len(cats))
    r[np.searchsorted(cats, ref_values)] = ref_counts / ref_counts.sum()
    c[np.searchsorted(cats, cur_values)] = cur_counts / cur_counts.sum()
    return psi(r, c)


def psi_categorical(ref, cur):
    """For discrete columns: compare category frequencies."""
    return psi_counts(*np.unique(ref, return_counts=True), *np.unique(cur, return_counts=True))


def quantile_edges(ref, bins=10):
    """Bin edges from reference quantiles, open at both ends."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def psi_quantile(ref, cur, bins=10):
    """For continuous columns: bins from reference quantiles."""
    edges = quantile_edges(ref, bins)
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    return psi(r, c)


def load(ym, version):
    f = pl.read_parquet(FEAT / f"ym={ym}" / "part-0.parquet")
    p = pl.read_parquet(OUT / f"model={version}" / f"ym={ym}" / "part-0.parquet",
                        columns=["row_id", "prediction"])
    df = f.join(p, on="row_id", how="inner")
    return df.sample(min(SAMPLE, df.height), seed=SEED)


def flag(v):
    return "MAJOR" if v > 0.25 else "moderate" if v > 0.1 else "ok"


def report(version, ref_ym, cur_ym):
    ref, cur = load(ref_ym, version), load(cur_ym, version)

    rows = []
    for col in drift_columns(CAT + NUM):     # every input column, model input or not: data drift is watched
                                             # apart from what the model uses (all our columns are discrete)
        v = psi_categorical(ref[col].drop_nulls().to_numpy(),
                            cur[col].drop_nulls().to_numpy())
        rows.append({"column": col, "psi": round(v, 4), "flag": flag(v),
                     "null_ref": round(ref[col].null_count() / ref.height, 3),
                     "null_cur": round(cur[col].null_count() / cur.height, 3)})
    v = psi_quantile(ref["prediction"].to_numpy(), cur["prediction"].to_numpy())
    rows.append({"column": "prediction", "psi": round(v, 4), "flag": flag(v),
                 "null_ref": 0.0, "null_cur": 0.0})

    mae = {ym: round(float((d["prediction"] - d[TARGET]).abs().mean()), 3)
           for ym, d in [(ref_ym, ref), (cur_ym, cur)]}

    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"drift_{version}_{ref_ym}_vs_{cur_ym}.json"
    out.write_text(json.dumps({"model_version": version, "reference": ref_ym,
                               "current": cur_ym, "mae": mae, "columns": rows},
                              indent=2))

    print(f"\n=== {cur_ym} vs {ref_ym} | MAE {mae} ===")
    with pl.Config(tbl_rows=20):
        print(pl.DataFrame(rows).sort("psi", descending=True))


if __name__ == "__main__":
    version, ref_ym, *cur_yms = sys.argv[1:]        # version ref_ym cur_ym [cur_ym ...]
    for ym in cur_yms:
        report(version, ref_ym, ym)