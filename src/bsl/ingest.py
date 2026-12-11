import sys
from pathlib import Path
import requests

URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{ym}.parquet"
RAW = Path("data/raw")


def download(ym: str) -> Path:
    out = RAW / f"ym={ym}" / "part-0.parquet"   # Hive-style partition
    if out.exists():                            # idempotent: skip if done
        print(f"skip {ym}")
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with requests.get(URL.format(ym=ym), stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.rename(out)                             # atomic commit
    print(f"ok {ym}")
    return out


if __name__ == "__main__":
    for ym in sys.argv[1:]:
        download(ym)