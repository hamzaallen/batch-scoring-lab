"""Keep a local models/ folder in step with the production `state` branch.

The batch pipeline promotes models by committing to the state branch; this loop copies
new bundles down so the online service can hot-reload them. Bundles are immutable, so only
new ones are copied, each via a temporary folder renamed into place. The CHAMPION pointer
is written last and atomically: the server never sees a pointer to a bundle that is not there.
Nothing is ever deleted.

Run: python src/bsl/sync_models.py      (BSL_SYNC_SECONDS=0 for a single pass)
"""
import io
import json
import os
import shutil
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = os.environ.get("BSL_REPO", "hamzaallen/batch-scoring-lab")
BRANCH = os.environ.get("BSL_STATE_BRANCH", "state")
TARGET = Path(os.environ.get("BSL_MODELS", "models"))
EVERY = float(os.environ.get("BSL_SYNC_SECONDS", "300"))


def api_request(url):
    """A GitHub API request; with GITHUB_TOKEN set (CI does), it is not subject to the anonymous rate limit."""
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"})
    if os.environ.get("GITHUB_TOKEN"):
        req.add_header("Authorization", f"Bearer {os.environ['GITHUB_TOKEN']}")
    return req


def head_sha():
    """One small API call; the archive is downloaded only when the branch moved."""
    with urllib.request.urlopen(api_request(f"https://api.github.com/repos/{REPO}/branches/{BRANCH}"), timeout=30) as r:
        return json.load(r)["commit"]["sha"]


def extract_models(tar_bytes, dest):
    """Write only regular files under models/ from a GitHub archive. Nothing outside dest."""
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
        for m in tar.getmembers():
            parts = Path(m.name).parts[1:]                     # drop the "<repo>-<sha>/" prefix
            if not m.isfile() or len(parts) < 2 or parts[0] != "models" or ".." in parts:
                continue
            out = dest.joinpath(*parts[1:])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(tar.extractfile(m).read())


def fetch_models(sha, dest):
    with urllib.request.urlopen(f"https://codeload.github.com/{REPO}/tar.gz/{sha}", timeout=120) as r:
        extract_models(r.read(), dest)


def sync_once(last_sha=None):
    sha = head_sha()
    if sha == last_sha:
        return sha, [], None
    staging = Path(tempfile.mkdtemp(prefix="models-"))
    try:
        fetch_models(sha, staging)
        TARGET.mkdir(parents=True, exist_ok=True)
        added = []
        for bundle in sorted(p for p in staging.iterdir() if p.is_dir()):
            if not (TARGET / bundle.name).exists():           # immutable: copy new bundles only
                tmp = TARGET / f".{bundle.name}.tmp"
                shutil.rmtree(tmp, ignore_errors=True)
                shutil.copytree(bundle, tmp)
                tmp.rename(TARGET / bundle.name)
                added.append(bundle.name)
        pointer = (staging / "CHAMPION").read_text()
        changed = None
        current = TARGET / "CHAMPION"
        if not current.exists() or current.read_text() != pointer:
            tmp = TARGET / ".CHAMPION.tmp"
            tmp.write_text(pointer)
            tmp.rename(current)                                # pointer last, atomically
            changed = pointer.strip()
        return sha, added, changed
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main():
    last = None
    while True:
        try:
            sha, added, changed = sync_once(last)
            if sha != last:
                print(f"state {sha[:7]}: {len(added)} new bundle(s)"
                      + (f", champion -> {changed}" if changed else ""), flush=True)
            last = sha
        except Exception as e:                                  # network hiccup: keep what we have, retry
            print(f"sync failed, will retry: {e!r}", flush=True)
        if EVERY <= 0:
            break
        time.sleep(EVERY)


if __name__ == "__main__":
    main()
