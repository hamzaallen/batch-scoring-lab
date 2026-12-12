import json, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

import joblib, numpy as np, polars as pl, sklearn, yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from features import CAT, NUM, TARGET, to_matrix   # single source of truth

FEAT = Path("data/features")
MODELS = Path("models")
FEATURES = CAT + NUM                    # column order is part of the contract
SAMPLE, SEED = 500_000, 42


def load(ym, n=None):
    df = pl.read_parquet(FEAT / f"ym={ym}" / "part-0.parquet",
                         columns=FEATURES + [TARGET])
    if n and df.height > n:
        df = df.sample(n, seed=SEED)
    X = to_matrix(df, FEATURES)   # nulls -> NaN
    return X, df[TARGET].to_numpy()


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def train(train_ym, valid_ym, version):
    out = MODELS / version
    if out.exists():
        sys.exit(f"{out} exists: versions are immutable, choose a new one")

    months = train_ym.split(",")                     # one month or a window
    parts = [load(m, SAMPLE // len(months)) for m in months]
    X_tr = np.vstack([p[0] for p in parts])
    y_tr = np.concatenate([p[1] for p in parts])
    X_va, y_va = load(valid_ym, SAMPLE)

    model = HistGradientBoostingRegressor(max_iter=200, random_state=SEED)
    model.fit(X_tr, y_tr)                    # handles NaN natively

    mae = mean_absolute_error(y_va, model.predict(X_va))
    mae_base = mean_absolute_error(y_va, np.full_like(y_va, np.median(y_tr)))
    print(f"valid MAE: model {mae:.2f} min | median baseline {mae_base:.2f} min")

    tmp = MODELS / f"{version}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    joblib.dump(model, tmp / "model.joblib")
    spec = {"features": FEATURES, "dtype": "float32", "target": TARGET,
            "filters": {TARGET: [1, 120]}}
    (tmp / "feature_spec.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    meta = {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "train_partition": months[-1], "train_partitions": months, "valid_partition": valid_ym,
        "train_rows": len(y_tr),
        "metrics": {"valid_mae": round(mae, 3),
                    "baseline_mae": round(mae_base, 3)},
        "git_commit": git_commit(),
        "sklearn_version": sklearn.__version__,
    }
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2))

    tmp.rename(out)                          # atomic commit, as before
    print(f"saved {out}")


if __name__ == "__main__":
    train(*sys.argv[1:4])   # train_ym valid_ym version