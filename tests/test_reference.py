import json

import numpy as np

import reference as R
from drift import flag

FEATURES = ["PULocationID", "pickup_hour", "pickup_month"]


def matrix(n, zones, seed=0):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.choice(zones, n), rng.integers(0, 24, n), np.full(n, 3)]).astype(np.float32)
    X[: n // 10, 0] = np.nan                                   # 10% missing zone
    return X


def test_profile_is_small_json_without_calendar_columns():
    X = matrix(5000, [1, 2, 3])
    p = json.loads(json.dumps(R.build(X, FEATURES, X[:, 1] * 2)))
    assert set(p["columns"]) == {"PULocationID", "pickup_hour"}
    assert p["columns"]["PULocationID"]["values"] == [1, 2, 3]
    assert p["columns"]["PULocationID"]["null_rate"] == 0.1
    assert len(p["prediction"]["fractions"]) == len(p["prediction"]["edges"]) + 1


def test_like_training_is_ok_and_shifted_is_flagged():
    p = R.build(matrix(5000, [1, 2, 3]), FEATURES, matrix(5000, [1, 2, 3])[:, 1] * 2)
    same, moved = matrix(5000, [1, 2, 3], seed=1), matrix(5000, [7, 8, 9], seed=2)
    zones = lambda X: X[:, 0][~np.isnan(X[:, 0])]
    assert flag(R.psi_column(p, "PULocationID", zones(same))) == "ok"
    assert flag(R.psi_prediction(p, same[:, 1] * 2)) == "ok"
    assert flag(R.psi_column(p, "PULocationID", zones(moved))) == "MAJOR"
    assert flag(R.psi_prediction(p, moved[:, 1] * 2 + 30)) == "MAJOR"
