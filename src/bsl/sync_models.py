"""Keep a local models/ folder in step with the models the batch pipeline promotes.

Two sources, same rules:
- the production `state` branch on GitHub (the default): the batch pipeline promotes models by
  committing there; every new bundle is copied;
- S3 (BSL_MODELS_SOURCE=s3://bucket/prefix, on EKS): `scripts/aws.sh models` publishes the state
  branch's models there, bundles first and the CHAMPION pointer last. Only the champion's bundle
  is copied: it is the one the API loads.
Bundles are immutable, so only new ones are copied, each via a temporary folder renamed into place.
The CHAMPION pointer is written last and atomically: the server never sees a pointer to a bundle
that is not there. Nothing is ever deleted.

Run: python src/bsl/sync_models.py      (BSL_SYNC_SECONDS=0 for a single pass)
"""
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

import s3store

REPO = os.environ.get("BSL_REPO", "hamzaallen/batch-scoring-lab")
BRANCH = os.environ.get("BSL_STATE_BRANCH", "state")
TARGET = Path(os.environ.get("BSL_MODELS", "models"))
EVERY = float(os.environ.get("BSL_SYNC_SECONDS", "300"))
SOURCE = os.environ.get("BSL_MODELS_SOURCE", "")      # empty: the state branch on GitHub
VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")    # a bundle name: never a path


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


def install(bundle, name):
    """Copy a complete bundle into TARGET under a temporary name, then rename it into place."""
    TARGET.mkdir(parents=True, exist_ok=True)
    tmp = TARGET / f".{name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(bundle, tmp)
    tmp.rename(TARGET / name)


def set_pointer(text):
    """Write CHAMPION atomically if it changed; return the new champion, or None."""
    current = TARGET / "CHAMPION"
    if current.exists() and current.read_text() == text:
        return None
    tmp = TARGET / ".CHAMPION.tmp"
    tmp.write_text(text)
    tmp.rename(current)
    return text.strip()


def sync_once_github(last_sha=None):
    sha = head_sha()
    if sha == last_sha:
        return sha, [], None
    staging = Path(tempfile.mkdtemp(prefix="models-"))
    try:
        fetch_models(sha, staging)
        added = []
        for bundle in sorted(p for p in staging.iterdir() if p.is_dir()):
            if not (TARGET / bundle.name).exists():           # immutable: copy new bundles only
                install(bundle, bundle.name)
                added.append(bundle.name)
        TARGET.mkdir(parents=True, exist_ok=True)
        changed = set_pointer((staging / "CHAMPION").read_text())   # pointer last
        return sha, added, changed
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def download_bundle(s3, bucket, prefix, version, dest):
    """Every object under <prefix>/<version>/ into dest; refuses keys that would leave dest."""
    root = s3store.key(prefix, version) + "/"
    n = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=root):
        for obj in page.get("Contents", []):
            parts = Path(obj["Key"][len(root):]).parts
            if not parts or ".." in parts or obj["Key"].endswith("/"):
                continue
            out = dest.joinpath(*parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, obj["Key"], str(out))
            n += 1
    if n == 0:
        raise FileNotFoundError(f"no files for {version} under s3://{bucket}/{root}")


def sync_once_s3(last=None):
    """The champion's bundle and the pointer. The publisher uploads the pointer after the bundle,
    and S3 lists every completed upload, so the bundle a pointer names is always complete."""
    s3 = s3store.client()
    bucket, prefix = s3store.split(SOURCE)
    text = s3.get_object(Bucket=bucket, Key=s3store.key(prefix, "CHAMPION"))["Body"].read().decode()
    version = text.strip()
    if not VERSION.fullmatch(version):
        raise ValueError(f"CHAMPION does not name a bundle: {version!r}")
    added = []
    if not (TARGET / version).exists():
        staging = Path(tempfile.mkdtemp(prefix="models-"))
        try:
            download_bundle(s3, bucket, prefix, version, staging)
            install(staging, version)
            added.append(version)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    return version, added, set_pointer(text)


def sync_once(last=None):
    """One pass; returns (what was seen: a commit or a champion, bundles added, new champion or None)."""
    return sync_once_s3(last) if s3store.is_s3(SOURCE) else sync_once_github(last)


def main():
    last, retry = None, 5.0
    while True:
        try:
            seen, added, changed = sync_once(last)
            if seen != last or added or changed:
                where = f"s3 champion {seen}" if s3store.is_s3(SOURCE) else f"state {seen[:7]}"
                print(f"{where}: {len(added)} new bundle(s)"
                      + (f", champion -> {changed}" if changed else ""), flush=True)
            last = seen
        except Exception as e:                                  # network hiccup: keep what we have, retry
            print(f"sync failed, will retry: {e!r}", flush=True)
        if EVERY <= 0:
            break
        if last is None:              # no champion yet, so the API cannot start: retry soon, backing off
            time.sleep(min(retry, EVERY))
            retry *= 2
        else:
            time.sleep(EVERY)


if __name__ == "__main__":
    main()
