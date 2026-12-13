"""Zone centres for the distance feature, from the TLC taxi-zone shapefile.

Writes src/bsl/zone_centroids.csv (LocationID, x_km, y_km in NY State Plane Long Island, EPSG:2263),
which is committed: static reference data, read the same way by training and scoring.
Zones sharing a LocationID in the shapefile are merged; IDs with no shape (264, 265, ...) get no row,
so their trips get a null distance, which the model reads as missing.
Usage: uv run --with pyshp python scripts/zone_centroids.py [taxi_zones.zip]
"""
import csv
import io
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import requests
import shapefile                                   # pyshp, only needed to run this script

URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"
OUT = Path("src/bsl/zone_centroids.csv")


def ring_moments(pts):
    """Signed area and first moments of one ring (shoelace). Holes have the opposite sign."""
    a = mx = my = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
        cross = x0 * y1 - x1 * y0
        a += cross
        mx += (x0 + x1) * cross
        my += (y0 + y1) * cross
    return a / 2, mx / 6, my / 6


def centroids(reader):
    """Area-weighted centre of every LocationID, over all its parts and holes."""
    acc = defaultdict(lambda: [0.0, 0.0, 0.0])
    for sr in reader.iterShapeRecords():
        loc, pts = int(sr.record["LocationID"]), sr.shape.points
        bounds = list(sr.shape.parts) + [len(pts)]
        for s, e in zip(bounds, bounds[1:]):
            a, mx, my = ring_moments([tuple(p[:2]) for p in pts[s:e]])
            acc[loc][0] += a
            acc[loc][1] += mx
            acc[loc][2] += my
    return {loc: (mx / a, my / a) for loc, (a, mx, my) in sorted(acc.items()) if a}


def open_shapes(raw):
    z = zipfile.ZipFile(io.BytesIO(raw))
    files = {Path(n).suffix.lower(): n for n in z.namelist() if Path(n).stem == "taxi_zones"}
    prj = z.read(files[".prj"]).decode()
    units = re.findall(r'UNIT\["([^"]*)",\s*([0-9.]+)', prj)          # the projected (linear) unit comes last
    if "long_island" not in prj.lower() or not units:
        sys.exit(f"unexpected projection, expected NY State Plane Long Island: {prj[:120]}")
    name, metres = units[-1]
    print(f"projection: NY State Plane Long Island, unit {name} = {float(metres)} m")
    reader = shapefile.Reader(shp=io.BytesIO(z.read(files[".shp"])), shx=io.BytesIO(z.read(files[".shx"])),
                              dbf=io.BytesIO(z.read(files[".dbf"])))
    return reader, float(metres) / 1000                                   # km per unit


def main(path=None):
    if path:
        raw = Path(path).read_bytes()
    else:
        r = requests.get(URL, timeout=60)
        r.raise_for_status()
        raw = r.content
    reader, km_per_unit = open_shapes(raw)
    cents = centroids(reader)
    rows = [(loc, round(x * km_per_unit, 3) + 0.0, round(y * km_per_unit, 3) + 0.0) for loc, (x, y) in cents.items()]
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["LocationID", "x_km", "y_km"])
        w.writerows(rows)
    xy = {loc: (x, y) for loc, x, y in rows}
    dist = lambda a, b: ((xy[a][0] - xy[b][0]) ** 2 + (xy[a][1] - xy[b][1]) ** 2) ** 0.5
    print(f"{OUT}: {len(rows)} zones; no shape for {sorted(set(range(1, 266)) - set(xy))}")
    if {132, 138, 230} <= set(xy):
        print(f"check: JFK -> Times Square {dist(132, 230):.1f} km, LaGuardia -> Times Square {dist(138, 230):.1f} km")


if __name__ == "__main__":
    main(*sys.argv[1:2])
