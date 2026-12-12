import json
import history


def write(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


def report(v, ref, cur, mae, nulls, pred_psi):
    return {"model_version": v, "reference": ref, "current": cur, "mae": {ref: 5.0, cur: mae},
            "columns": [
                {"column": "RatecodeID", "psi": 0.01, "flag": "ok", "null_ref": 0.1, "null_cur": nulls},
                {"column": "prediction", "psi": pred_psi, "flag": "ok", "null_ref": 0.0, "null_cur": 0.0}]}


def test_history_old_and_new_logs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    c, r = tmp_path / "data/cycles", tmp_path / "data/reports"
    # before v0.7.1: no compare block, promotion inferred from champion_after
    write(c / "2025-01.json", {"month": "2025-01", "status": "ok", "steps": {}, "champion_after": "vB"})
    write(r / "drift_vA_2024-12_vs_2025-01.json", report("vA", "2024-12", "2025-01", 5.5, 0.20, 0.01))
    # v0.7.1 and later: compare block present
    write(c / "2025-02.json", {"month": "2025-02", "status": "ok", "champion_after": "vB",
          "steps": {"compare": {"champion": "vB", "challenger": "vC", "challenger_mae": 5.9,
                                "gain": 0.005, "promoted": False}}})
    write(r / "drift_vB_2025-01_vs_2025-02.json", report("vB", "2025-01", "2025-02", 6.0, 0.25, 0.02))

    df = history.build()
    first, second = df.row(0, named=True), df.row(1, named=True)
    assert df["month"].to_list() == ["2025-01", "2025-02"]
    assert first["champion"] == "vA" and first["promoted"] and first["challenger"] is None
    assert second["mae"] == 6.0 and second["null_rate"] == 0.25 and second["prediction_psi"] == 0.02
    assert second["challenger"] == "vC" and not second["promoted"]
    assert (r / "production_history.csv").exists()
