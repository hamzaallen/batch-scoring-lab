"""Flatten the cycle logs and drift reports into one production history table."""
import json
from pathlib import Path
import polars as pl

CYCLES, REPORTS = Path("data/cycles"), Path("data/reports")
OUT = REPORTS / "production_history.csv"

SCHEMA = {
    "month": pl.Utf8, "status": pl.Utf8, "champion": pl.Utf8, "mae": pl.Float64,
    "null_rate": pl.Float64, "prediction_psi": pl.Float64,
    "challenger": pl.Utf8, "challenger_mae": pl.Float64, "gain": pl.Float64, "baseline_mae": pl.Float64,
    "champion_after": pl.Utf8, "promoted": pl.Boolean,
}


def drift_report(month, champion):
    reports = [json.loads(p.read_text()) for p in sorted(REPORTS.glob(f"drift_*_vs_{month}.json"))]
    for r in reports:                       # re-run months: prefer the champion's report
        if r["model_version"] == champion:
            return r
    return reports[-1] if reports else None


def rows():
    prev_after = None
    for path in sorted(CYCLES.glob("*.json")):
        log = json.loads(path.read_text())
        month, after = log["month"], log.get("champion_after")
        cmp = log.get("steps", {}).get("compare")
        cmp = cmp if isinstance(cmp, dict) else {}      # absent before v0.7.1, or "skipped"
        r = drift_report(month, cmp.get("champion") or prev_after)
        cols = {c["column"]: c for c in r["columns"]} if r else {}
        champion = r["model_version"] if r else cmp.get("champion")
        yield {
            "month": month,
            "status": log.get("status"),
            "champion": champion,
            "mae": r["mae"].get(month) if r else None,
            "null_rate": max((c["null_cur"] for n, c in cols.items() if n != "prediction"), default=None),
            "prediction_psi": cols.get("prediction", {}).get("psi"),
            "challenger": cmp.get("challenger"),
            "challenger_mae": cmp.get("challenger_mae"),
            "gain": cmp.get("gain"),
            "baseline_mae": cmp.get("baseline_mae"),
            "champion_after": after,
            "promoted": cmp["promoted"] if cmp else bool(after and champion and after != champion),
        }
        prev_after = after or prev_after


def build():
    df = pl.DataFrame(list(rows()), schema=SCHEMA)
    REPORTS.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    df.write_csv(tmp)
    tmp.rename(OUT)                          # atomic, like every other output
    return df


if __name__ == "__main__":
    print(build())
