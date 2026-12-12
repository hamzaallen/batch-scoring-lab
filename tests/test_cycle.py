import json
import pytest
import cycle as C


@pytest.mark.parametrize("ym,k,expected", [
    ("2024-01", 1, "2024-02"),
    ("2024-12", 1, "2025-01"),
    ("2024-01", -1, "2023-12"),
    ("2024-03", 0, "2024-03"),
])
def test_shift(ym, k, expected):
    assert C.shift(ym, k) == expected


def test_last_done_ignores_failed_cycles(tmp_path, monkeypatch):
    (tmp_path / "2024-06.json").write_text(json.dumps({"status": "ok"}))
    (tmp_path / "2024-07.json").write_text(json.dumps({"status": "failed"}))
    monkeypatch.setattr(C, "CYCLES", tmp_path)
    assert C.last_done() == "2024-06"

def test_window_spans_year_boundary():
    assert C.window("2025-02") == ["2024-11", "2024-12", "2025-01"]


def test_window_spans_year_boundary():
    assert C.window("2025-02", k=3) == ["2024-11", "2024-12", "2025-01"]


def test_default_window_is_one_year():
    w = C.window("2025-01")
    assert len(w) == 12 and w[0] == "2024-01" and w[-1] == "2024-12"

def test_champion_reference_is_last_month_of_window(tmp_path, monkeypatch):
    (tmp_path / "CHAMPION").write_text("vx\n")
    (tmp_path / "vx").mkdir()
    (tmp_path / "vx" / "meta.json").write_text(
        json.dumps({"train_partition": "2024-11,2024-12,2025-01"}))
    monkeypatch.setattr(C, "MODELS", tmp_path)
    assert C.champion() == ("vx", "2025-01")
