import polars as pl
import routes


def test_table_keeps_common_routes_and_join_leaves_unknown_null(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data/features/ym=2025-01"
    d.mkdir(parents=True)
    common = pl.DataFrame({"PULocationID": [1] * 40, "DOLocationID": [2] * 40,
                           "duration_min": [10.0] * 20 + [20.0] * 20})
    rare = pl.DataFrame({"PULocationID": [3] * 5, "DOLocationID": [4] * 5, "duration_min": [7.0] * 5})
    pl.concat([common, rare]).with_columns(pl.col("PULocationID", "DOLocationID").cast(pl.Int32)) \
      .write_parquet(d / "part-0.parquet")

    t = routes.build_table(["2025-01"])
    assert t.height == 1 and t["route_median"][0] == 15.0          # rare route dropped

    trips = pl.DataFrame({"PULocationID": [1, 3], "DOLocationID": [2, 4]}).cast(pl.Int32)
    out = routes.add(trips, t).sort("PULocationID")
    assert out["route_median"].to_list() == [15.0, None]           # unknown route -> null
