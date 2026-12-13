"""Copy the production state (models/ and data/) from the state branch into this folder, once.

The Kubernetes CronJob runs this before a cycle, so the cluster works on its own copy of the
state and never pushes anything back: production stays on GitHub Actions.

Run: python src/bsl/restore_state.py
"""
import io
import tarfile
import urllib.request
from pathlib import Path

from sync_models import REPO, head_sha

KEEP = ("models", "data")


def extract_state(tar_bytes, dest, keep=KEEP):
    """Write only regular files under models/ and data/ from a GitHub archive. Nothing outside dest."""
    n = 0
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
        for m in tar.getmembers():
            parts = Path(m.name).parts[1:]                     # drop the "<repo>-<sha>/" prefix
            if not m.isfile() or len(parts) < 2 or parts[0] not in keep or ".." in parts:
                continue
            out = dest.joinpath(*parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(tar.extractfile(m).read())
            n += 1
    return n


def main(dest=Path(".")):
    sha = head_sha()
    with urllib.request.urlopen(f"https://codeload.github.com/{REPO}/tar.gz/{sha}", timeout=300) as r:
        n = extract_state(r.read(), dest)
    print(f"state {sha[:7]}: {n} files restored", flush=True)


if __name__ == "__main__":
    main()
