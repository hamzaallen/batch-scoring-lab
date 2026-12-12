import sys
from pathlib import Path
import polars as pl

FEAT = Path("data/features")
MIN_ROWS = 100_000

# column -> allowed range and maximum null fraction
RULES = {
    "PULocationID":    {"min": 1, "max": 265, "max_null_frac": 0.0},
    "DOLocationID":    {"min": 1, "max": 265, "max_null_frac": 0.0},
    "VendorID":        {"max_null_frac": 0.0},
    # 2025-05: nulls rising across all vendors (16% Jan -> 27% May 2025). Limits raised deliberately; revisit if above 35%.
    "RatecodeID":      {"min": 1, "max": 99, "max_null_frac": 0.40, "warn_null_frac": 0.30},
    "passenger_count": {"min": 0, "max": 9,  "max_null_frac": 0.40, "warn_null_frac": 0.30},
    "pickup_hour":     {"min": 0, "max": 23,  "max_null_frac": 0.0},
    "pickup_dow":      {"min": 1, "max": 7,   "max_null_frac": 0.0},
    "pickup_month":    {"min": 1, "max": 12, "max_null_frac": 0.0},
}


def validate(path: Path) -> tuple[list[str], list[str]]:
    lf = pl.scan_parquet(path)
    missing = set(RULES) - set(lf.collect_schema().names())
    if missing:
        return [f"missing columns: {sorted(missing)}"], []

    aggs = [pl.len().alias("n"), pl.col("row_id").n_unique().alias("row_id_unique")]
    for c in RULES:
        aggs += [pl.col(c).null_count().alias(f"{c}__nulls"),
                 pl.col(c).min().alias(f"{c}__min"),
                 pl.col(c).max().alias(f"{c}__max")]
    s = lf.select(aggs).collect().row(0, named=True)

    n = s["n"]
    if n < MIN_ROWS:
        return [f"too few rows: {n:,} < {MIN_ROWS:,}"], []

    errors, warnings = [], []
    if s["row_id_unique"] != n:
        errors.append("row_id not unique")
    for c, r in RULES.items():
        frac = s[f"{c}__nulls"] / n
        if frac > r["max_null_frac"]:
            errors.append(f"{c}: null fraction {frac:.3f} > {r['max_null_frac']}")
        elif frac > r.get("warn_null_frac", 1.0):
            warnings.append(f"{c}: null fraction {frac:.3f} > {r['warn_null_frac']}")
        lo, hi = s[f"{c}__min"], s[f"{c}__max"]
        if "min" in r and lo is not None and lo < r["min"]:
            errors.append(f"{c}: min {lo} < {r['min']}")
        if "max" in r and hi is not None and hi > r["max"]:
            errors.append(f"{c}: max {hi} > {r['max']}")
    return errors, warnings


if __name__ == "__main__":
    for ym in sys.argv[1:]:
        errs, warns = validate(FEAT / f"ym={ym}" / "part-0.parquet")
        print(ym, "ERRORS" if errs else "OK", errs or "", warns or "")

