import sys
from pathlib import Path
import polars as pl

from features import TARGET

FEAT, OUT, MODELS = Path("data/features"), Path("data/output"), Path("models")
MIN_GAIN = 0.02          # challenger must cut MAE by at least 2%


def metrics(version, ym, truth):
    p = pl.read_parquet(OUT / f"model={version}" / f"ym={ym}" / "part-0.parquet",
                        columns=["row_id", "prediction"])
    j = truth.join(p, on="row_id")
    err = j["prediction"] - j[TARGET]
    return {"rows": j.height, "mae": float(err.abs().mean()), "bias": float(err.mean())}


def main(champion, challenger, ym):
    truth = pl.read_parquet(FEAT / f"ym={ym}" / "part-0.parquet",
                            columns=["row_id", TARGET])
    a, b = metrics(champion, ym, truth), metrics(challenger, ym, truth)
    assert a["rows"] == b["rows"] == truth.height, "models scored different rows"
    y = truth[TARGET]
    base = float((y - y.median()).abs().mean())     # best constant guess, in hindsight

    gain = (a["mae"] - b["mae"]) / a["mae"]
    for name, m in [(champion, a), (challenger, b)]:
        print(f"{name}: MAE {m['mae']:.3f} | bias {m['bias']:+.3f}")
    print(f"MAE gain: {gain:+.1%} (threshold {MIN_GAIN:.0%})")
    print(f"median baseline: MAE {base:.3f}")

    promoted = gain >= MIN_GAIN
    if promoted:
        tmp = MODELS / "CHAMPION.tmp"
        tmp.write_text(challenger + "\n")
        tmp.rename(MODELS / "CHAMPION")          # atomic switch
        print(f"PROMOTED {challenger}")
    else:
        print(f"KEEP {champion}")

    return {"champion": champion, "challenger": challenger,
            "champion_mae": round(a["mae"], 4), "challenger_mae": round(b["mae"], 4),
            "champion_bias": round(a["bias"], 4), "challenger_bias": round(b["bias"], 4),
            "gain": round(gain, 4), "threshold": MIN_GAIN, "promoted": promoted,
            "baseline_mae": round(base, 4)}


if __name__ == "__main__":
    main(*sys.argv[1:4])     # champion challenger ym
