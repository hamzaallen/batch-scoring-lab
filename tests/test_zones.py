import polars as pl

import zones


def test_distance_between_zone_centres_keeps_row_order_and_nulls_unknown_zones():
    centres = pl.DataFrame({"LocationID": [1, 2], "x_km": [0.0, 3.0], "y_km": [0.0, 4.0]}).cast({"LocationID": pl.Int32})
    trips = pl.DataFrame({"PULocationID": [2, 1, 1, 264], "DOLocationID": [1, 2, 1, 1]}).cast(pl.Int32)
    out = zones.add(trips, centres)
    assert out.columns == ["PULocationID", "DOLocationID", "zone_distance_km"]
    assert out["PULocationID"].to_list() == [2, 1, 1, 264]                 # order kept
    assert out["zone_distance_km"].to_list() == [5.0, 5.0, 0.0, None]      # symmetric, same zone 0, unknown null
    assert out["zone_distance_km"].dtype == pl.Float32


def test_committed_centres_look_like_new_york():
    t = zones.table()
    assert t.height >= 260 and t["LocationID"].is_unique().all()
    trips = pl.DataFrame({"PULocationID": [132, 138], "DOLocationID": [230, 230]}).cast(pl.Int32)
    jfk, lga = zones.add(trips, t)["zone_distance_km"].to_list()
    assert 15 < jfk < 25 and 7 < lga < 14                                  # airports to Times Square
