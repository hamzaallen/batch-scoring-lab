import json
import joblib
import pytest
import sklearn
import yaml
import score as S


def make_bundle(root, version, sk_version):
    d = root / version
    d.mkdir(parents=True)
    (d / "feature_spec.yaml").write_text(yaml.safe_dump({"features": ["a"], "dtype": "float32"}))
    (d / "meta.json").write_text(json.dumps({"sklearn_version": sk_version}))
    joblib.dump({"model": "stub"}, d / "model.joblib")


def test_bundle_loads_with_matching_version(tmp_path, monkeypatch):
    make_bundle(tmp_path, "vok", sklearn.__version__)
    monkeypatch.setattr(S, "MODELS", tmp_path)
    model, spec = S.load_bundle("vok")
    assert model == {"model": "stub"} and spec["features"] == ["a"]


def test_bundle_refuses_other_version(tmp_path, monkeypatch):
    make_bundle(tmp_path, "vold", "0.1.0")
    monkeypatch.setattr(S, "MODELS", tmp_path)
    with pytest.raises(RuntimeError, match="trained with scikit-learn 0.1.0"):
        S.load_bundle("vold")
