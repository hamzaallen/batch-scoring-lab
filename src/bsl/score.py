import json, sys, time, uuid
from datetime import datetime, timezone
from pathlib import Path
from validate import validate

import joblib, polars as pl, pyarrow.dataset as ds, pyarrow.parquet as pq, yaml

import sklearn
from features import to_matrix
import routes
import zones

FEAT, OUT = Path("data/features"), Path("data/output")
RUNS, MODELS = Path("data/runs"), Path("models")
BATCH = 100_000


def now():
    return datetime.now(timezone.utc).isoformat()


def load_bundle(version):
    d = MODELS / version
    spec = yaml.safe_load((d / "feature_spec.yaml").read_text())
    trained = json.loads((d / "meta.json").read_text()).get("sklearn_version")
    if trained and trained.split(".")[:2] != sklearn.__version__.split(".")[:2]:
        raise RuntimeError(f"{version} was trained with scikit-learn {trained}, "
                           f"running {sklearn.__version__}: retrain it or pin the version")
    if (d / "routes.parquet").exists():               # derived features ship with the bundle
        spec["route_table"] = routes.keyed(pl.read_parquet(d / "routes.parquet"))   # key once, not per request
    if (d / routes.BAND_FILE).exists():
        spec["route_band_table"] = routes.keyed(pl.read_parquet(d / routes.BAND_FILE))
    if (d / zones.FILE).exists():                     # the bundle's own copy: never the code's current CSV
        spec["zone_table"] = zones.table(d / zones.FILE)
    return joblib.load(d / "model.joblib"), spec


def add_derived(df, spec):
    """Derived features from the bundle's own lookup tables. One code path for training,
    batch scoring and online serving, so the three cannot disagree."""
    if spec.get("route_table") is not None:
        df = routes.add(df, spec["route_table"])
    if spec.get("zone_table") is not None:
        df = zones.add(df, spec["zone_table"])
    if spec.get("route_band_table") is not None:
        df = routes.add_band(df, spec["route_band_table"])
    return df


def score_partition(ym, model, spec, version, run_id):
    src = FEAT / f"ym={ym}" / "part-0.parquet"
    out = OUT / f"model={version}" / f"ym={ym}" / "part-0.parquet"
    if out.exists():
        return {"status": "skipped"}

    dataset = ds.dataset(src, format="parquet")
    missing = set(spec["features"]) - set(dataset.schema.names)
    if missing:                                     # contract check
        raise ValueError(f"missing features: {sorted(missing)}")

    errors, warnings = validate(src)
    if errors:
        raise ValueError("validation failed: " + "; ".join(errors))

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    rows, writer = 0, None
    try:
        for rb in dataset.to_batches(columns=["row_id", *spec["features"]],
                                     batch_size=BATCH):
            df = pl.from_arrow(rb)
            df = add_derived(df, spec)
            cols = spec["features"] + spec.get("derived", [])
            pred = model.predict(to_matrix(df, cols, spec["dtype"]))
            table = df.select("row_id").with_columns(
                pl.Series("prediction", pred, dtype=pl.Float32),
                pl.lit(version).alias("model_version"),
                pl.lit(run_id).alias("run_id"),
            ).to_arrow()
            writer = writer or pq.ParquetWriter(tmp, table.schema)
            writer.write_table(table)
            rows += table.num_rows
    finally:
        if writer:
            writer.close()

    if rows == 0:
        raise ValueError("empty partition")
    tmp.rename(out)                                 # atomic commit
    return {"status": "scored", "rows": rows, "warnings": warnings}


def run(version, yms):
    if version == "champion":
        version = (MODELS / "CHAMPION").read_text().strip()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    model, spec = load_bundle(version)
    manifest = {"run_id": run_id, "model_version": version,
                "started_at": now(), "partitions": {}}

    for ym in yms:
        t0 = time.perf_counter()
        try:
            res = score_partition(ym, model, spec, version, run_id)
        except Exception as e:
            res = {"status": "failed", "error": repr(e)}
        res["seconds"] = round(time.perf_counter() - t0, 2)
        manifest["partitions"][ym] = res
        print(ym, res)

    failed = any(p["status"] == "failed" for p in manifest["partitions"].values())
    manifest.update(finished_at=now(), status="failed" if failed else "ok")
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{run_id}.json").write_text(json.dumps(manifest, indent=2))
    return manifest                       # was: sys.exit(...)


def main(version, yms):
    manifest = run(version, yms)
    sys.exit(1 if manifest["status"] == "failed" else 0)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])            # version ym [ym ...]; schedulers read exit codes
