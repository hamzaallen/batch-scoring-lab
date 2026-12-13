import io
import tarfile

import restore_state as R


def tarball(files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_restore_keeps_models_and_data_only(tmp_path):
    n = R.extract_state(tarball({
        "repo-abc/models/CHAMPION": b"v1\n",
        "repo-abc/models/v1/meta.json": b"{}",
        "repo-abc/data/cycles/2026-10.json": b"{}",
        "repo-abc/README.md": b"not state",                    # ignored
        "repo-abc/data/../../evil": b"x",                      # path escape: ignored
    }), tmp_path)
    files = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert files == ["data/cycles/2026-10.json", "models/CHAMPION", "models/v1/meta.json"]
    assert n == 3
