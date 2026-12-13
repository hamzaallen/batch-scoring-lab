"""Drift on live traffic, two ways:
- vs training: the last N days against the profile saved in the bundle of the model that
  served them, so drift away from what the model learned shows up;
- vs previous: the last N days against the N days before, so sudden shifts show up.

Same feature function (pickup_features) and PSI code as the batch drift report.
Usage: python src/bsl/live_drift.py [days]     (default 7; whole weeks compare weekdays too)
"""
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import polars as pl

import reference
from drift import drift_columns, flag, psi_categorical, psi_quantile
from features import BOOKING, pickup_features

LIVE = Path(os.environ.get("BSL_LOG_DIR", "data/live"))
MODELS = Path(os.environ.get("BSL_MODELS", "models"))
MIN_ROWS = 500                            # below this, PSI is noise: report, do not flag
TOO_LITTLE = f"not enough traffic (need {MIN_ROWS} rows)"


def read(start, end):
    """Logged trips with start <= date < end."""
    files = [f for i in range((end - start).days)
             for f in sorted((LIVE / f"date={start + timedelta(days=i)}").glob("part-*.parquet"))]
    return pickup_features(pl.concat([pl.read_parquet(f) for f in files])) if files else None


def columns(days):
    cols = drift_columns(BOOKING)
    if days % 7:                          # weekday mix only compares over whole weeks
        cols.remove("pickup_dow")
    return cols


def row(col, v, null_ref, null_cur):
    return {"column": col, "psi": round(v, 4), "flag": flag(v),
            "null_ref": round(null_ref, 3), "null_cur": round(null_cur, 3)}


def vs_training(cur, days):
    version = cur["model_version"].mode().sort()[0]          # the model that served most trips
    served = cur.filter(pl.col("model_version") == version)
    out = {"model_version": version, "rows": served.height}
    if not (MODELS / version).exists():
        out["status"] = f"bundle {version} not found in {MODELS}"
        return out
    prof = reference.load(MODELS / version)
    if prof is None:
        out["status"] = f"no training profile in {version} (bundles trained before v0.14.0 have none)"
        return out
    if served.height < MIN_ROWS:
        out["status"] = TOO_LITTLE
        return out
    rows = [row(c, reference.psi_column(prof, c, served[c].drop_nulls().to_numpy()),
                prof["columns"][c]["null_rate"], served[c].null_count() / served.height)
            for c in columns(days) if c in prof["columns"]]
    rows.append(row("prediction", reference.psi_prediction(prof, served["prediction"].to_numpy()), 0.0, 0.0))
    out.update(status="ok", columns=rows)
    return out


def vs_previous(ref, cur, days, window):
    out = {"window": window, "rows": 0 if ref is None else ref.height}
    if ref is None or min(ref.height, cur.height) < MIN_ROWS:
        out["status"] = TOO_LITTLE + " in each window"
        return out
    rows = [row(c, psi_categorical(ref[c].drop_nulls().to_numpy(), cur[c].drop_nulls().to_numpy()),
                ref[c].null_count() / ref.height, cur[c].null_count() / cur.height)
            for c in columns(days)]
    rows.append(row("prediction", psi_quantile(ref["prediction"].to_numpy(), cur["prediction"].to_numpy()), 0.0, 0.0))
    out.update(status="ok", columns=rows)
    return out


def report(days=7, today=None):
    today = today or date.today()
    cur_start, ref_start = today - timedelta(days=days - 1), today - timedelta(days=2 * days - 1)
    cur = read(cur_start, today + timedelta(days=1))
    out = {"current": [str(cur_start), str(today)], "rows": 0 if cur is None else cur.height}
    if cur is None:
        out["status"] = "no traffic logged in the current window"
        return out
    out["models"] = sorted(cur["model_version"].unique().to_list())
    out["vs_training"] = vs_training(cur, days)
    out["vs_previous"] = vs_previous(read(ref_start, cur_start), cur, days,
                                     [str(ref_start), str(cur_start - timedelta(days=1))])
    return out


def show(r):
    print(json.dumps({k: r[k] for k in ("current", "rows", "models", "status") if k in r}))
    parts = {"vs training": r.get("vs_training"), "vs previous": r.get("vs_previous")}
    for name, part in parts.items():
        if part:
            print(f"{name}: {part['status']}")
    table = {}
    for name, part in parts.items():
        for c in (part or {}).get("columns", []):
            table.setdefault(c["column"], {})[name] = f"{c['psi']:>8.4f}  {c['flag']:<9}"
    if table:
        print(f"  {'column':<26}{'vs training':<19}{'vs previous':<19}")
        for col, v in table.items():
            print(f"  {col:<26}{v.get('vs training', '-'):<19}{v.get('vs previous', '-'):<19}")


if __name__ == "__main__":
    r = report(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
    reports = LIVE / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / f"live_drift_{r['current'][1]}.json").write_text(json.dumps(r, indent=2))
    show(r)
