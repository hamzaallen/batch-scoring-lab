import pytest

import s3store


def test_split_and_key():
    assert s3store.split("s3://bucket/models/") == ("bucket", "models")
    assert s3store.split("s3://bucket") == ("bucket", "")
    assert s3store.key("live", "date=2026-12-14", "part-1.parquet") == "live/date=2026-12-14/part-1.parquet"
    assert s3store.key("", "CHAMPION") == "CHAMPION"
    for not_s3 in ("data/live", "s3:///models"):
        with pytest.raises(ValueError):
            s3store.split(not_s3)
