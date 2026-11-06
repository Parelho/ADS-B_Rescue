from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import requests  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from PIL import Image  # noqa: E402

# --------------------------------------------------------------------------
# Design constants (taken from PlaneMap.tsx / icons.ts / geo.ts)
# --------------------------------------------------------------------------
TILE_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Topo_Map/MapServer/tile/{z}/{y}/{x}"
)
TRAVELED_COLOR, TRAVELED_WEIGHT, TRAVELED_OPACITY = "blue", 5, 0.8
PRED_COLOR, PRED_WEIGHT, PRED_OPACITY, PRED_DASH = "#6b7280", 3, 0.9, (6, 8)
AREA_COLOR, AREA_FILL_OPACITY, AREA_WEIGHT = "#3b82f6", 0.15, 2
AREA_RADIUS_DEG = 0.08
PLANE_COLOR = "#dc2626"
AIRPORT_TYPES = {"small_airport", "medium_airport", "large_airport"}

TILE = 256
EARTH_R = 6378137.0
MAX_LAT = 85.0511287798


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def make_circle(lat: float, lon: float, radius_deg: float = AREA_RADIUS_DEG,
                points: int = 72) -> list[tuple[float, float]]:
    """Port of makeCircle() in lib/geo.ts. Returns [(lat, lon), ...]."""
    coords = []
    cos_lat = max(math.cos(math.radians(lat)), 1e-6)
    for i in range(points + 1):
        a = 2 * math.pi * i / points
        coords.append((lat + radius_deg * math.sin(a),
                       lon + radius_deg * math.cos(a) / cos_lat))
    return coords


def merc(lat, lon):
    """WGS84 -> Web Mercator meters (vectorised)."""
    lat = np.clip(np.asarray(lat, float), -MAX_LAT, MAX_LAT)
    lon = np.asarray(lon, float)
    x = EARTH_R * np.radians(lon)
    y = EARTH_R * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))
    return x, y


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def parse_trajectory(value):
    """`trajectory` may be a JSON list (Supabase json/jsonb) or a JSON string (CSV)."""
    if value is None or value == "":
        return []
    if isinstance(value, str):
        value = json.loads(value)
    return value or []


def fetch_latest_supabase() -> dict:
    url = os.environ.get("VITE_SUPABASE_URL") or os.environ.get("SUPABASE_URL")
    if not url:
        sys.exit("VITE_SUPABASE_URL is not set (put it in the environment or a .env file).")
    headers = {}
    key = os.environ.get("VITE_SUPABASE_API_KEY") or os.environ.get("SUPABASE_API_KEY")
    auth = os.environ.get("VITE_SUPABASE_AUTHORIZATION") or os.environ.get("SUPABASE_AUTHORIZATION")
    if key:
        headers["apikey"] = key
    if auth:
        headers["Authorization"] = f"Bearer {auth}"

    # Highest id first, only one row -> the latest trajectory.
    r = requests.get(
        f"{url.rstrip('/')}/rest/v1/trajectory",
        params={"select": "*", "order": "id.desc", "limit": 1},
        headers=headers,
        timeout=20,
    )
    r.raise_for_status()
    rows = r.json()
    if not rows:
        sys.exit("The trajectory table returned no rows.")
    return rows[0]


def fetch_latest_csv(path: str) -> dict:
    csv.field_size_limit(sys.maxsize)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{path} has no rows.")
    if "id" not in rows[0]:
        sys.exit(f"{path} has no 'id' column.")

    def key(row):
        try:
            return float(row["id"])
        except (TypeError, ValueError):
            return float("-inf")

    return max(rows, key=key)


def split_trajectory(row: dict):
    """Port of normalizePlanes(): route = pred False, predicted = pred True."""
    pts = [p for p in parse_trajectory(row.get("trajectory"))
           if isinstance(p.get("timestamp"), (int, float))]
    # The stored list is not guaranteed to be in chronological order, so sort by
    # timestamp (stable) to make route[-1] the true last real point.
    route = sorted((p for p in pts if not p.get("pred")), key=lambda p: p["timestamp"])
    pred = sorted((p for p in pts if p.get("pred")), key=lambda p: p["timestamp"])
    return route, pred


def load_origin_airport(csv_path: str, lat: float, lon: float, delta: float = 0.2):
    """First airport within +/- delta degrees of the first route point (as in the app)."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("type") not in AIRPORT_TYPES:
                continue
            try:
                a_lat, a_lon = float(row["latitude_deg"]), float(row["longitude_deg"])
            except (KeyError, ValueError):
                continue
            if abs(a_lat - lat) <= delta and abs(a_lon - lon) <= delta:
                return a_lat, a_lon
    return None


# --------------------------------------------------------------------------
# Basemap (Esri World Topo tiles stitched into one image)
# --------------------------------------------------------------------------
def fetch_basemap(xmin, ymin, xmax, ymax, px_width):
    """Returns (PIL image, (left, right, bottom, top) in mercator meters) or None."""
    world = 2 * math.pi * EARTH_R
    # zoom such that the bbox is ~px_width pixels wide at 1 tile = 256 px
    z = int(math.ceil(math.log2(world * px_width / (xmax - xmin) / TILE)))
    z = max(0, min(z, 17))
    n = 2 ** z

    def to_tile(x, y):
        return ((x + world / 2) / world * n, (world / 2 - y) / world * n)

    tx0, ty0 = to_tile(xmin, ymax)
    tx1, ty1 = to_tile(xmax, ymin)
    x0, x1 = int(math.floor(tx0)), int(math.floor(tx1))
    y0, y1 = max(0, int(math.floor(ty0))), min(n - 1, int(math.floor(ty1)))

    coords = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    sess = requests.Session()
    sess.headers["User-Agent"] = "latest-trajectory-plotter/1.0"

    def get(xy):
        x, y = xy
        try:
            r = sess.get(TILE_URL.format(z=z, x=x % n, y=y), timeout=15)
            r.raise_for_status()
            return Image.open(io.BytesIO(r.content)).convert("RGB")
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=8) as ex:
        tiles = list(ex.map(get, coords))
    ok = sum(t is not None for t in tiles)
    if ok == 0:
        return None
    if ok < len(tiles):
        print(f"warning: {len(tiles) - ok}/{len(tiles)} map tiles failed to download",
              file=sys.stderr)

    mosaic = Image.new("RGB", ((x1 - x0 + 1) * TILE, (y1 - y0 + 1) * TILE), (234, 234, 234))
    for (x, y), t in zip(coords, tiles):
        if t is not None:
            mosaic.paste(t, ((x - x0) * TILE, (y - y0) * TILE))

    # mosaic extent in mercator meters
    left = x0 / n * world - world / 2
    right = (x1 + 1) / n * world - world / 2
    top = world / 2 - y0 / n * world
    bottom = world / 2 - (y1 + 1) / n * world
    return mosaic, (left, right, bottom, top)


# --------------------------------------------------------------------------
# Icons (drawn as vector paths so no font is required)
# --------------------------------------------------------------------------
def plane_marker(heading_deg: float) -> MPath:
    """Top-down airplane silhouette, nose pointing to `heading_deg` (clockwise from north)."""
    # nose up, unit-ish coordinates
    v = np.array([
        (0.0, 1.00), (0.09, 0.70), (0.10, 0.25), (0.95, -0.15), (0.95, -0.32),
        (0.10, -0.12), (0.08, -0.62), (0.34, -0.80), (0.34, -0.92), (0.0, -0.84),
        (-0.34, -0.92), (-0.34, -0.80), (-0.08, -0.62), (-0.10, -0.12),
        (-0.95, -0.32), (-0.95, -0.15), (-0.10, 0.25), (-0.09, 0.70),
    ])
    a = math.radians(-heading_deg)  # clockwise
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return MPath(np.vstack([v @ rot.T, v[:1] @ rot.T]),
                 [MPath.MOVETO] + [MPath.LINETO] * (len(v) - 1) + [MPath.CLOSEPOLY])


def draw_airport_pin(ax, x, y, px_scale):
    """Blue pin with white outline (icons.ts airportIcon), anchored at its tip."""
    h = 28 * px_scale * 0.72  # points
    s = h / 40.0
    # pin outline, original viewBox 32x40, tip at (16, 37.5)
    t = np.linspace(0, 1, 40)
    circle = [(16 + 15 * math.cos(math.pi * (0.0 + k)), 16 - 15 * math.sin(math.pi * k))
              for k in t]  # top half-circle
    body = circle + [(16.6, 37.5), (16, 38.5), (15.4, 37.5)]
    pts = np.array([((px - 16) * s, (37.5 - py) * s) for px, py in body])
    path = MPath(np.vstack([pts, pts[:1]]),
                 [MPath.MOVETO] + [MPath.LINETO] * (len(pts) - 1) + [MPath.CLOSEPOLY])
    ax.scatter([x], [y], marker=path, s=(2 * h) ** 2, c="#3b82f6",
               edgecolors="white", linewidths=1.5 * px_scale * 0.72, zorder=6)


# --------------------------------------------------------------------------
# Main rendering
# --------------------------------------------------------------------------
def render(row: dict, out_path: str, width: int, height: int, scale: float,
           airports_csv: str | None, pad: float) -> None:
    route, pred = split_trajectory(row)
    if not route:
        sys.exit(f"Trajectory id={row.get('id')} has no traveled (pred=false) points.")

    last = route[-1]
    area = make_circle(last["lat"], last["lon"], AREA_RADIUS_DEG)

    # ---- everything in mercator meters
    rx, ry = merc([p["lat"] for p in route], [p["lon"] for p in route])
    if pred:
        px_, py_ = merc([p["lat"] for p in pred], [p["lon"] for p in pred])
    else:
        px_, py_ = np.array([]), np.array([])
    ax_, ay_ = merc([a[0] for a in area], [a[1] for a in area])

    origin = None
    if airports_csv:
        origin = load_origin_airport(airports_csv, route[0]["lat"], route[0]["lon"])
    if origin:
        ox, oy = merc(*origin)

    all_x = np.concatenate([rx, px_, ax_])
    all_y = np.concatenate([ry, py_, ay_])
    cx, cy = (all_x.min() + all_x.max()) / 2, (all_y.min() + all_y.max()) / 2
    w, h = (all_x.max() - all_x.min()) * (1 + 2 * pad), (all_y.max() - all_y.min()) * (1 + 2 * pad)
    aspect = width / height
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    xmin, xmax, ymin, ymax = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2

    # ---- figure with a single axes filling the whole canvas (no decorations)
    dpi = 100
    fig = plt.figure(figsize=(width * scale / dpi, height * scale / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_facecolor("#eaeaea")

    base = fetch_basemap(xmin, ymin, xmax, ymax, width)
    if base is None:
        print("warning: could not download basemap tiles; using a plain background.",
              file=sys.stderr)
    else:
        img, (l, r, b, t) = base
        ax.imshow(img, extent=(l, r, b, t), interpolation="bilinear", zorder=0, aspect="auto")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

    pt = 0.72 * scale  # CSS px -> points at our render scale

    # search area (drawn first, like the app's polygon sits under the lines)
    rgb = matplotlib.colors.to_rgb(AREA_COLOR)
    ax.add_patch(Polygon(np.column_stack([ax_, ay_]), closed=True,
                         facecolor=(*rgb, AREA_FILL_OPACITY),
                         edgecolor=(*rgb, 1.0),
                         linewidth=AREA_WEIGHT * pt, zorder=2))

    # predicted route (dashed gray). Leaflet dashArray is in px, scaled by line weight in mpl.
    if len(pred) > 0:
        ax.plot(px_, py_, color=PRED_COLOR, alpha=PRED_OPACITY, linewidth=PRED_WEIGHT * pt,
                dashes=(PRED_DASH[0] / PRED_WEIGHT, PRED_DASH[1] / PRED_WEIGHT),
                dash_capstyle="butt", solid_joinstyle="round", zorder=3)

    # traveled route (solid blue)
    ax.plot(rx, ry, color=TRAVELED_COLOR, alpha=TRAVELED_OPACITY, linewidth=TRAVELED_WEIGHT * pt,
            solid_capstyle="round", solid_joinstyle="round", zorder=4)

    if origin:
        draw_airport_pin(ax, ox, oy, scale)

    # red plane at the latest traveled position
    heading = float(last.get("heading") or 0)
    ax.scatter([rx[-1]], [ry[-1]], marker=plane_marker(heading), s=(36 * 1.1 * pt) ** 2,
               c=PLANE_COLOR, edgecolors="black", linewidths=1.2 * pt, zorder=7)

    # Write to a temp file then rename, so readers never see a half-written PNG.
    tmp_path = f"{out_path}.tmp.png"
    fig.savefig(tmp_path, dpi=dpi, facecolor="#eaeaea")
    os.replace(tmp_path, out_path)
    plt.close(fig)
    print(f"saved {out_path}  (trajectory id={row.get('id')}, icao={row.get('icao')}, "
          f"callsign={row.get('callsign')}, {len(route)} traveled / {len(pred)} predicted points)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", default="latest_trajectory.png")
    ap.add_argument("--csv", help="read from a CSV backup instead of Supabase (needs an 'id' column)")
    ap.add_argument("--airports", help="airports.csv (OurAirports format) to draw the origin airport pin")
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--width", type=int, default=1400, help="map width in CSS-like px (default 1400)")
    ap.add_argument("--height", type=int, default=900)
    ap.add_argument("--scale", type=float, default=2.0, help="output pixel ratio (default 2 -> 2800x1800)")
    ap.add_argument("--interval", type=float, default=0,
                    help="seconds between runs; 0 (default) = run once and exit. "
                         "Use 300 to query Supabase and rebuild the image every 5 minutes")
    ap.add_argument("--padding", type=float, default=0.15, help="extra margin around the data (fraction)")
    args = ap.parse_args()

    load_env_file(Path(args.env_file))

    def run_once() -> None:
        row = fetch_latest_csv(args.csv) if args.csv else fetch_latest_supabase()
        render(row, args.output, args.width, args.height, args.scale, args.airports, args.padding)

    if args.interval <= 0:
        run_once()
        return

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    print(f"running every {args.interval:g}s -> {args.output}", flush=True)
    while True:
        started = time.monotonic()
        try:
            run_once()
        except (Exception, SystemExit) as e:  # keep looping; the previous PNG stays in place
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] run failed: {e!r}", file=sys.stderr, flush=True)
        # fixed cadence: subtract the time the run itself took
        time.sleep(max(0.0, args.interval - (time.monotonic() - started)))


if __name__ == "__main__":
    main()