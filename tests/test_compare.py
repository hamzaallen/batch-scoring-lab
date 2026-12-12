import polars as pl
import compare

YM = "2025-04"


def setup(tmp_path, monkeypatch, champ_err, chall_err):
    monkeypatch.chdir(tmp_path)
    truth = pl.DataFrame({"row_id": [0, 1, 2, 3], "duration_min": [10.0, 20.0, 30.0, 40.0]})
    f = tmp_path / "data/features" / f"ym={YM}"
    f.mkdir(parents=True)
    truth.write_parquet(f / "part-0.parquet")
    for v, e in [("vA", champ_err), ("vB", chall_err)]:
        d = tmp_path / "data/output" / f"model={v}" / f"ym={YM}"
        d.mkdir(parents=True)
        truth.select("row_id", (pl.col("duration_min") + e).alias("prediction")) \
             .write_parquet(d / "part-0.parquet")
    (tmp_path / "models").mkdir()


def test_promotes_and_returns_result(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch, 1.0, 0.5)
    r = compare.main("vA", "vB", YM)
    assert r["promoted"] and r["gain"] == 0.5
    assert r["baseline_mae"] == 10.0          # |y - median 25| = 15, 5, 5, 15
    assert (tmp_path / "models/CHAMPION").read_text().strip() == "vB"


def test_keeps_below_threshold(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch, 1.0, 0.99)
    r = compare.main("vA", "vB", YM)
    assert not r["promoted"] and r["challenger"] == "vB"
    assert not (tmp_path / "models/CHAMPION").exists()
