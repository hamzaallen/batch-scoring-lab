import cycle as cyc


def fake(monkeypatch, published_until, results):
    done = ["2025-01"]
    monkeypatch.setattr(cyc, "last_done", lambda: done[-1])
    monkeypatch.setattr(cyc, "available", lambda ym: ym <= published_until)

    def fake_cycle():
        code = results.pop(0)
        if code == 0:
            done.append(cyc.shift(done[-1], 1))   # success moves the state forward
        return code
    monkeypatch.setattr(cyc, "cycle", fake_cycle)
    return done


def test_stops_when_nothing_published(monkeypatch):
    done = fake(monkeypatch, "2025-03", [0, 0, 0, 0])
    assert cyc.run(10) == 0 and done == ["2025-01", "2025-02", "2025-03"]


def test_respects_the_limit(monkeypatch):
    done = fake(monkeypatch, "2025-12", [0, 0, 0])
    assert cyc.run(2) == 0 and done[-1] == "2025-03"


def test_stops_at_first_failure(monkeypatch):
    done = fake(monkeypatch, "2025-12", [0, 1, 0])
    assert cyc.run(5) == 1 and done == ["2025-01", "2025-02"]


def test_network_error_in_sensor_means_not_published(monkeypatch):
    import requests

    def boom(*a, **k):
        raise requests.ConnectionError("network down")
    monkeypatch.setattr(cyc.requests, "head", boom)
    assert cyc.available("2026-11") is False
