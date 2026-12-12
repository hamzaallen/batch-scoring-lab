import numpy as np
import polars as pl
import pytest
import score as S
import validate as V
from features import CAT, NUM


class ZeroModel:
    def predict(self, X):
        return np.zeros(len(X))


@pytest.fixture
def setup(tmp_path, monkeypatch, make_features):
    feat, out = tmp_path / "features", tmp_path / "output"
    p = feat / "ym=2024-01" / "part-0.parquet"
    p.parent.mkdir(parents=True)
    make_features(n=200).write_parquet(p)
    monkeypatch.setattr(S, "FEAT", feat)
    monkeypatch.setattr(S, "OUT", out)
    monkeypatch.setattr(V, "MIN_ROWS", 10)
    return out, {"features": CAT + NUM, "dtype": "float32"}


def test_scoring_is_idempotent_and_atomic(setup):
    out, spec = setup
    r1 = S.score_partition("2024-01", ZeroModel(), spec, "vtest", "run1")
    r2 = S.score_partition("2024-01", ZeroModel(), spec, "vtest", "run2")
    assert r1["status"] == "scored" and r1["rows"] == 200
    assert r2["status"] == "skipped"
    df = pl.read_parquet(out / "model=vtest" / "ym=2024-01" / "part-0.parquet")
    assert df.height == 200 and df["row_id"].n_unique() == 200
    assert not list(out.rglob("*.tmp"))


def test_missing_feature_is_refused(setup):
    _, spec = setup
    spec["features"] = spec["features"] + ["not_a_column"]
    with pytest.raises(ValueError, match="missing features"):
        S.score_partition("2024-01", ZeroModel(), spec, "vtest", "run1")
