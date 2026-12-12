import polars as pl
import pytest
import validate as V


@pytest.fixture(autouse=True)
def small_min_rows(monkeypatch):
    monkeypatch.setattr(V, "MIN_ROWS", 10)


def with_nulls(df, col, frac):
    k = int(len(df) * frac)
    return df.with_columns(
        pl.when(pl.int_range(pl.len()) < k).then(None).otherwise(pl.col(col)).alias(col))


def run(df, tmp_path):
    p = tmp_path / "part.parquet"
    df.write_parquet(p)
    return V.validate(p)


def test_valid_partition_passes(make_features, tmp_path):
    assert run(make_features(), tmp_path) == ([], [])


def test_out_of_range_zone_is_error(make_features, tmp_path):
    df = make_features().with_columns(pl.lit(999).cast(pl.Int32).alias("PULocationID"))
    errors, _ = run(df, tmp_path)
    assert any("PULocationID: max" in e for e in errors)


def test_moderate_nulls_warn(make_features, tmp_path):
    errors, warnings = run(with_nulls(make_features(), "passenger_count", 0.15), tmp_path)
    assert errors == [] and any("passenger_count" in w for w in warnings)


def test_heavy_nulls_error(make_features, tmp_path):
    errors, _ = run(with_nulls(make_features(), "passenger_count", 0.30), tmp_path)
    assert any("passenger_count: null fraction" in e for e in errors)


def test_duplicate_row_id_is_error(make_features, tmp_path):
    df = make_features().with_columns(pl.lit(0).cast(pl.UInt32).alias("row_id"))
    errors, _ = run(df, tmp_path)
    assert "row_id not unique" in errors


def test_too_few_rows(make_features, tmp_path):
    errors, _ = run(make_features(n=5), tmp_path)
    assert errors and "too few rows" in errors[0]
