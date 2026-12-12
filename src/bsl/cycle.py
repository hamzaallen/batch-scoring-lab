import json, sys, traceback
from datetime import datetime, timezone
from pathlib import Path
import requests

from ingest import URL, RAW, download
from features import build
from score import run as score
from train import train
from compare import main as compare
from drift import report as drift

MODELS, CYCLES = Path("models"), Path("data/cycles")


def now():
    return datetime.now(timezone.utc).isoformat()


def shift(ym, k):
    y, m = map(int, ym.split("-"))
    t = y * 12 + (m - 1) + k
    return f"{t // 12:04d}-{t % 12 + 1:02d}"


def last_done():
    """State = last SUCCESSFUL cycle, so a failed month is retried next run."""
    ok = [p.stem for p in CYCLES.glob("*.json")
          if json.loads(p.read_text())["status"] == "ok"]
    if ok:
        return max(ok)
    return max(p.name.split("=")[1] for p in RAW.glob("ym=*"))  # bootstrap


def available(ym):
    return requests.head(URL.format(ym=ym), timeout=30).status_code == 200


def champion():
    v = (MODELS / "CHAMPION").read_text().strip()
    meta = json.loads((MODELS / v / "meta.json").read_text())
    return v, meta["train_partition"]


def cycle():
    ym = shift(last_done(), 1)
    if not available(ym):
        print(f"{ym}: not published yet, nothing to do")
        return 0

    log = {"month": ym, "started_at": now(), "steps": {}}
    try:
        champ, ref = champion()
        prev = shift(ym, -1)
        for m in sorted({ref, prev, ym}):        # everything this cycle reads
            download(m)
            build(m)
        log["steps"]["ingest_features"] = "ok"

        m = score(champ, [ref, ym])               # ref month needed for drift
        log["steps"]["score"] = m["partitions"]
        if m["status"] == "failed":
            raise RuntimeError(f"scoring failed: {m['partitions']}")

        drift(champ, ref, ym)
        log["steps"]["drift"] = "ok"

        prev = shift(ym, -1)
        chall = "v" + prev.replace("-", "")       # e.g. v202405
        if chall != champ:
            if not (MODELS / chall).exists():
                train(prev, ym, chall)
            score(chall, [ym])
            compare(champ, chall, ym)
        log["champion_after"] = (MODELS / "CHAMPION").read_text().strip()
        log["status"] = "ok"
    except Exception:
        log["status"] = "failed"
        log["error"] = traceback.format_exc()
        print(f"ALERT: cycle {ym} failed", file=sys.stderr)

    log["finished_at"] = now()
    CYCLES.mkdir(parents=True, exist_ok=True)
    (CYCLES / f"{ym}.json").write_text(json.dumps(log, indent=2, default=str))
    return 0 if log["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(cycle())