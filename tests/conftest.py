import numpy as np
import polars as pl
import pytest


@pytest.fixture
def make_features():
    """Factory for a small, valid feature partition."""
    def _make(n=100, seed=0):
        rng = np.random.default_rng(seed)
        return pl.DataFrame({
            "row_id": np.arange(n, dtype=np.uint32),
            "PULocationID": rng.integers(1, 266, n).astype(np.int32),
            "DOLocationID": rng.integers(1, 266, n).astype(np.int32),
            "VendorID": rng.choice([1, 2], n).astype(np.int32),
            "RatecodeID": rng.choice([1, 2], n).astype(np.int64),
            "passenger_count": rng.integers(1, 5, n).astype(np.int64),
            "passenger_count_missing": np.zeros(n, dtype=np.int8),
            "pickup_hour": rng.integers(0, 24, n).astype(np.int8),
            "pickup_dow": rng.integers(1, 8, n).astype(np.int8),
            "pickup_month": np.full(n, 1, dtype=np.int8),
            "duration_min": rng.uniform(1, 60, n),
        })
    return _make


@pytest.fixture
def s3_bucket(monkeypatch):
    """A private bucket in moto's in-memory S3: nothing reaches AWS, no credentials needed."""
    moto = pytest.importorskip("moto")
    import s3store
    for name in ("AWS_PROFILE", "AWS_CONTAINER_CREDENTIALS_FULL_URI", "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-1")
    s3store.client.cache_clear()
    with moto.mock_aws():
        s3 = s3store.client()
        s3.create_bucket(Bucket="bsl-test", CreateBucketConfiguration={"LocationConstraint": "eu-west-1"})
        yield s3
    s3store.client.cache_clear()
