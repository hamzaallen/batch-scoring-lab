import numpy as np
import polars as pl
import features as F


def test_to_matrix_order_dtype_and_nan():
    df = pl.DataFrame({"b": [1, None], "a": [3, 4]})
    X = F.to_matrix(df, ["a", "b"])
    assert X.dtype == np.float32
    assert X[0].tolist() == [3.0, 1.0]
    assert np.isnan(X[1, 1])
