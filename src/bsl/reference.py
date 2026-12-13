"""Training profile: what the training data looked like, saved in each model bundle.

Frequency tables and prediction bins, not rows: a few KB, safe to ship with the model.
Live drift compares traffic against it, so it catches drift away from what the model
learned, not only changes from one week to the next.
"""
import json

import numpy as np

from drift import drift_columns, psi, psi_counts, quantile_edges

FILE = "profile.json"


def _num(v):
    return int(v) if float(v).is_integer() else float(v)


def build(X, features, preds):
    """X: training matrix with `features` as its first columns (nulls as NaN); preds: model output on X."""
    columns = {}
    for name in drift_columns(features):                      # calendar columns excluded, as in batch
        col = X[:, features.index(name)]
        seen = col[~np.isnan(col)]
        values, counts = np.unique(seen, return_counts=True)
        columns[name] = {"values": [_num(v) for v in values], "counts": counts.tolist(),
                         "null_rate": round(1 - len(seen) / len(col), 4)}
    edges = quantile_edges(preds)
    fractions = np.histogram(preds, edges)[0] / len(preds)
    return {"rows": int(len(X)), "columns": columns,
            "prediction": {"edges": edges[1:-1].tolist(), "fractions": fractions.round(6).tolist()}}


def load(bundle):
    f = bundle / FILE
    return json.loads(f.read_text()) if f.exists() else None


def psi_column(profile, name, values):
    """PSI of current values of one column against its training frequencies."""
    ref = profile["columns"][name]
    return psi_counts(np.asarray(ref["values"]), np.asarray(ref["counts"]),
                      *np.unique(values, return_counts=True))


def psi_prediction(profile, preds):
    """PSI of current predictions against the training prediction bins."""
    p = profile["prediction"]
    edges = np.r_[-np.inf, p["edges"], np.inf]
    return psi(np.asarray(p["fractions"]), np.histogram(preds, edges)[0] / len(preds))
