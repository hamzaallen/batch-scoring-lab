import numpy as np
import drift as D


def test_psi_identical_is_zero():
    x = np.random.default_rng(0).normal(size=10_000)
    assert D.psi_quantile(x, x) < 1e-9


def test_psi_detects_major_shift():
    rng = np.random.default_rng(0)
    assert D.psi_quantile(rng.normal(0, 1, 10_000), rng.normal(1, 1, 10_000)) > 0.25


def test_psi_categorical_new_category_is_finite():
    v = D.psi_categorical(np.array([1, 1, 2, 2]), np.array([1, 2, 3, 3]))
    assert np.isfinite(v) and v > 0.25


def test_calendar_columns_excluded_from_drift():
    assert D.drift_columns(["pickup_hour", "pickup_month", "VendorID"]) == ["pickup_hour", "VendorID"]
