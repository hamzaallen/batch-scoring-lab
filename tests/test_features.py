import numpy as np
import polars as pl
import features as F


def test_to_matrix_order_dtype_and_nan():
    df = pl.DataFrame({"b": [1, None], "a": [3, 4]})
    X = F.to_matrix(df, ["a", "b"])
    assert X.dtype == np.float32
    assert X[0].tolist() == [3.0, 1.0]
    assert np.isnan(X[1, 1])


def test_build_keeps_raw_row_id_and_drops_wrong_month_and_broken_trips(tmp_path, monkeypatch):
    from datetime import datetime, timedelta
    monkeypatch.chdir(tmp_path)
    raw = tmp_path / "data/raw/ym=2025-03"
    raw.mkdir(parents=True)
    t = datetime(2025, 3, 10, 8)
    pick = [datetime(2025, 2, 28, 23), t, t, t]                        # row 0: wrong month
    mins = [10, 0.5, 15, 200]                                           # row 1: too short, row 3: too long
    pl.DataFrame({
        "VendorID": [1, 2, 1, 2], "RatecodeID": [1, 1, None, 1], "passenger_count": [1, 2, None, 1],
        "PULocationID": [10, 11, 12, 13], "DOLocationID": [20, 21, 22, 23],
        "tpep_pickup_datetime": pick,
        "tpep_dropoff_datetime": [p + timedelta(minutes=m) for p, m in zip(pick, mins)],
    }).write_parquet(raw / "part-0.parquet")

    df = pl.read_parquet(F.build("2025-03"))
    assert df["row_id"].to_list() == [2]                    # row_id is the raw position, kept after filters
    assert df["duration_min"][0] == 15.0
    assert df["passenger_count_missing"][0] == 1            # explicit mask for the null


def test_pickup_features_on_a_single_request_row():
    from datetime import datetime
    row = pl.DataFrame({"tpep_pickup_datetime": [datetime(2026, 11, 3, 8, 30)], "passenger_count": [None]},
                       schema={"tpep_pickup_datetime": pl.Datetime("us"), "passenger_count": pl.Int64})
    f = F.pickup_features(row).row(0, named=True)
    assert (f["pickup_hour"], f["pickup_dow"], f["pickup_month"], f["passenger_count_missing"]) == (8, 2, 11, 1)
