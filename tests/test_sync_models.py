import io
import tarfile
from pathlib import Path

import pytest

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


def publish(s3, files):
    """What scripts/aws.sh models does: the bundles, then the pointer."""
    for rel, text in files.items():
        if rel != "CHAMPION":
            s3.put_object(Bucket="bsl-test", Key=f"models/{rel}", Body=text.encode())
    if "CHAMPION" in files:
        s3.put_object(Bucket="bsl-test", Key="models/CHAMPION", Body=files["CHAMPION"].encode())


@pytest.fixture
def from_s3(tmp_path, monkeypatch, s3_bucket):
    monkeypatch.setattr(S, "SOURCE", "s3://bsl-test/models")
    monkeypatch.setattr(S, "TARGET", tmp_path / "models")
    return s3_bucket


def test_s3_copies_the_champion_bundle_and_moves_the_pointer_last(tmp_path, from_s3):
    publish(from_s3, {"v1/meta.json": "{}", "v1/model.joblib": "m1", "v1/../escape": "x",
                      "v0/meta.json": "{}", "CHAMPION": "v1\n"})
    assert S.sync_once() == ("v1", ["v1"], "v1")
    models = tmp_path / "models"
    files = sorted(p.relative_to(models).as_posix() for p in models.rglob("*") if p.is_file())
    assert files == ["CHAMPION", "v1/meta.json", "v1/model.joblib"]   # the champion only, nothing outside it
    assert S.sync_once("v1") == ("v1", [], None)                       # nothing new: nothing downloaded

    (models / "v1/meta.json").write_text("local")                      # bundles are never overwritten
    publish(from_s3, {"v2/meta.json": "{}", "CHAMPION": "v2\n"})
    assert S.sync_once("v1") == ("v2", ["v2"], "v2")
    assert (models / "CHAMPION").read_text() == "v2\n"
    assert (models / "v1/meta.json").read_text() == "local"

    publish(from_s3, {"CHAMPION": "v1\n"})                             # a rollback: already here
    assert S.sync_once("v2") == ("v1", [], "v1")


def test_s3_pointer_must_name_a_bundle(tmp_path, from_s3):
    publish(from_s3, {"CHAMPION": "../../etc\n"})
    with pytest.raises(ValueError):
        S.sync_once()
    assert not (tmp_path / "models/CHAMPION").exists()


def test_s3_missing_bundle_keeps_the_old_champion(tmp_path, from_s3):
    publish(from_s3, {"v1/meta.json": "{}", "CHAMPION": "v1\n"})
    S.sync_once()
    publish(from_s3, {"CHAMPION": "v9\n"})                             # a pointer to nothing
    with pytest.raises(FileNotFoundError):
        S.sync_once("v1")
    models = tmp_path / "models"
    assert (models / "CHAMPION").read_text() == "v1\n" and not (models / "v9").exists()
    assert not list(models.glob(".*"))                                 # no half-copied leftovers


def test_retries_soon_until_the_first_champion(monkeypatch):
    results = iter([OSError("no network"), OSError("no network"), ("v1", ["v1"], "v1"), ("v1", [], None)])

    def fake_sync(last=None):
        r = next(results)
        if isinstance(r, Exception):
            raise r
        return r
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 4:
            raise KeyboardInterrupt
    monkeypatch.setattr(S, "sync_once", fake_sync)
    monkeypatch.setattr(S, "EVERY", 300.0)
    monkeypatch.setattr(S.time, "sleep", fake_sleep)
    with pytest.raises(KeyboardInterrupt):
        S.main()
    assert sleeps == [5.0, 10.0, 300.0, 300.0]       # fast while there is nothing to serve, then the normal pace
