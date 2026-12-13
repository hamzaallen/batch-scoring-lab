"""Drift on live traffic: the last N days of logged requests against the N days before.

Same feature function (pickup_features) and PSI functions as the batch drift report.
The serving host has no training data, so the reference is earlier traffic: this catches
sudden shifts in what callers send and in what the model predicts.
Usage: python src/bsl/live_drift.py [days]     (default 7; whole weeks compare weekdays too)
"""
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from drift import drift_columns, flag, psi_categorical, psi_quantile
from features import CAT, NUM, pickup_features

LIVE = Path(os.environ.get("BSL_LOG_DIR", "data/live"))
MIN_ROWS = 500                            # below this, PSI is noise: report, do not flag


def read(start, end):
    """Logged trips with start <= date < end."""
    files = [f for i in range((end - start).days)
             for f in sorted((LIVE / f"date={start + timedelta(days=i)}").glob("part-*.parquet"))]
    return pickup_features(pl.concat([pl.read_parquet(f) for f in files])) if files else None


def report(days=7, today=None):
    today = today or date.today()
    cur_start, ref_start = today - timedelta(days=days - 1), today - timedelta(days=2 * days - 1)
    ref, cur = read(ref_start, cur_start), read(cur_start, today + timedelta(days=1))
    out = {"reference": [str(ref_start), str(cur_start - timedelta(days=1))], "current": [str(cur_start), str(today)],
           "rows": {"reference": 0 if ref is None else ref.height, "current": 0 if cur is None else cur.height}}
    if min(out["rows"].values()) < MIN_ROWS:
        out["status"] = f"not enough traffic (need {MIN_ROWS} rows in each window)"
        return out
    rows = []
    cols = drift_columns(CAT + NUM)
    if days % 7:                          # weekday mix only compares over whole weeks
        cols.remove("pickup_dow")
    for col in cols:
        v = psi_categorical(ref[col].drop_nulls().to_numpy(), cur[col].drop_nulls().to_numpy())
        rows.append({"column": col, "psi": round(v, 4), "flag": flag(v),
                     "null_ref": round(ref[col].null_count() / ref.height, 3),
                     "null_cur": round(cur[col].null_count() / cur.height, 3)})
    v = psi_quantile(ref["prediction"].to_numpy(), cur["prediction"].to_numpy())
    rows.append({"column": "prediction", "psi": round(v, 4), "flag": flag(v), "null_ref": 0.0, "null_cur": 0.0})
    out.update(status="ok", models=sorted(cur["model_version"].unique().to_list()), columns=rows)
    return out


if __name__ == "__main__":
    r = report(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
    reports = LIVE / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / f"live_drift_{r['current'][1]}.json").write_text(json.dumps(r, indent=2))
    print(json.dumps({k: r[k] for k in ("reference", "current", "rows", "status")}))
    for c in r.get("columns", []):
        print(f"  {c['column']:<26}{c['psi']:>8}  {c['flag']}")
