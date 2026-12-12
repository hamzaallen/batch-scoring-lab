import json, sys, traceback
from datetime import datetime, timezone
from pathlib import Path
import requests

from ingest import URL, RAW, download
from features import build
from score import run as score
from train import train
from compare import main as compare
from history import build as build_history
from drift import report as drift

MODELS, CYCLES = Path("models"), Path("data/cycles")

WINDOW = 12


def window(ym, k=WINDOW):
    """The k months before ym, oldest first."""
    return [shift(ym, -i) for i in range(k, 0, -1)]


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
    try:
        return requests.head(URL.format(ym=ym), timeout=30).status_code == 200
    except requests.RequestException as e:          # network hiccup: not a failure, retry next run
        print(f"{ym}: availability check failed ({e!r}), will retry next run")
        return False


def champion():
    v = (MODELS / "CHAMPION").read_text().strip()
    meta = json.loads((MODELS / v / "meta.json").read_text())
    return v, meta["train_partition"].split(",")[-1]


def cycle():
    ym = shift(last_done(), 1)
    if not available(ym):
        print(f"{ym}: not published yet, nothing to do")
        return 0

    log = {"month": ym, "started_at": now(), "steps": {}}
    try:
        champ, ref = champion()
        train_months = window(ym)
        for m in sorted({ref, ym, *train_months}):   # everything this cycle reads
            download(m)
            build(m)
        log["steps"]["ingest_features"] = "ok"

        m = score(champ, [ref, ym])               # ref month needed for drift
        log["steps"]["score"] = m["partitions"]
        if m["status"] == "failed":
            raise RuntimeError(f"scoring failed: {m['partitions']}")

        drift(champ, ref, ym)
        log["steps"]["drift"] = "ok"

        chall = "v" + train_months[-1].replace("-", "") + f"w{WINDOW}"   # e.g. v202609w12
        if chall != champ:
            if not (MODELS / chall).exists():
                train(",".join(train_months), ym, chall)
            score(chall, [ym])
            log["steps"]["compare"] = compare(champ, chall, ym)
        else:
            log["steps"]["compare"] = "skipped: challenger is the champion"
        log["champion_after"] = (MODELS / "CHAMPION").read_text().strip()
        log["status"] = "ok"
    except Exception:
        log["status"] = "failed"
        log["error"] = traceback.format_exc()
        print(f"ALERT: cycle {ym} failed", file=sys.stderr)

    log["finished_at"] = now()
    CYCLES.mkdir(parents=True, exist_ok=True)
    (CYCLES / f"{ym}.json").write_text(json.dumps(log, indent=2, default=str))
    try:
        build_history()
    except Exception:
        print(f"ALERT: history rebuild failed\n{traceback.format_exc()}", file=sys.stderr)
    return 0 if log["status"] == "ok" else 1


def run(max_months=1):
    """Backfill: process up to max_months published months in order.
    Stops when the next month is not published, or at the first failure."""
    for _ in range(max_months):
        ym = shift(last_done(), 1)
        if not available(ym):
            print(f"{ym}: not published yet, nothing to do")
            return 0
        if cycle() != 0:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(run(int(sys.argv[1]) if len(sys.argv) > 1 else 1))