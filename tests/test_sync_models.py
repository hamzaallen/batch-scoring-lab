import io
import tarfile
from pathlib import Path

import sync_models as S


def tarball(files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_extract_keeps_only_models(tmp_path):
    S.extract_models(tarball({
        "repo-abc/models/CHAMPION": b"v1\n",
        "repo-abc/models/v1/meta.json": b"{}",
        "repo-abc/data/cycles/2025-01.json": b"{}",            # not a model: ignored
        "repo-abc/models/../../evil": b"x",                    # path escape: ignored
    }), tmp_path)
    files = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert files == ["CHAMPION", "v1/meta.json"]


def test_sync_copies_new_bundles_and_moves_the_pointer_last(tmp_path, monkeypatch):
    state = {"sha": "a" * 40, "files": {"CHAMPION": "v1\n", "v1/meta.json": "{}"}}

    def fake_fetch(sha, dest):
        for rel, text in state["files"].items():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            (dest / rel).write_text(text)
    monkeypatch.setattr(S, "TARGET", tmp_path / "models")
    monkeypatch.setattr(S, "head_sha", lambda: state["sha"])
    monkeypatch.setattr(S, "fetch_models", fake_fetch)

    sha, added, changed = S.sync_once()
    assert added == ["v1"] and changed == "v1"
    assert S.sync_once(sha) == (sha, [], None)                # branch unchanged: no download

    (tmp_path / "models/v1/meta.json").write_text("local")    # existing bundles are never overwritten
    state.update(sha="b" * 40, files={"CHAMPION": "v2\n", "v1/meta.json": "{}", "v2/meta.json": "{}"})
    _, added, changed = S.sync_once(sha)
    assert added == ["v2"] and changed == "v2"
    assert (tmp_path / "models/CHAMPION").read_text() == "v2\n"
    assert (tmp_path / "models/v1/meta.json").read_text() == "local"


def test_api_requests_use_a_token_only_when_given(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert S.api_request("https://api.github.com/x").get_header("Authorization") is None
    monkeypatch.setenv("GITHUB_TOKEN", "t0ken")
    assert S.api_request("https://api.github.com/x").get_header("Authorization") == "Bearer t0ken"
