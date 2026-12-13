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


def test_band_table_and_join_use_the_trip_time_band(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data/features/ym=2025-01"
    d.mkdir(parents=True)
    trips = lambda hour, dow, minutes: pl.DataFrame({"PULocationID": [1] * 40, "DOLocationID": [2] * 40,
                                                     "pickup_hour": [hour] * 40, "pickup_dow": [dow] * 40,
                                                     "duration_min": [minutes] * 40})
    pl.concat([trips(8, 2, 30.0), trips(2, 7, 10.0)]).with_columns(       # weekday rush 30 min, Sunday night 10
        pl.col("PULocationID", "DOLocationID").cast(pl.Int32), pl.col("pickup_hour", "pickup_dow").cast(pl.Int8)
    ).write_parquet(d / "part-0.parquet")

    route, bands = routes.build_tables(["2025-01"])
    assert route["route_median"].to_list() == [20.0]                    # overall median mixes both
    assert dict(zip(bands["time_band"], bands["route_band_median"])) == {1: 30.0, 5: 10.0}

    new = pl.DataFrame({"PULocationID": [1, 1, 1], "DOLocationID": [2, 2, 2],
                        "pickup_hour": [8, 2, 13], "pickup_dow": [3, 6, 3]}).cast(
        {"PULocationID": pl.Int32, "DOLocationID": pl.Int32, "pickup_hour": pl.Int8, "pickup_dow": pl.Int8})
    out = routes.add_band(new, bands)
    assert out["route_band_median"].to_list() == [30.0, 10.0, None]    # rush, Saturday night, unseen midday
    assert out.columns == ["PULocationID", "DOLocationID", "pickup_hour", "pickup_dow", "route_band_median"]
