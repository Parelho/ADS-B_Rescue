from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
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
# Keep the same theoretical 15:1 glide footprint as the React application.
AREA_COLOR, AREA_FILL_COLOR, AREA_FILL_OPACITY, AREA_WEIGHT = "#2563eb", "#60a5fa", 0.12, 2
GLIDE_RATIO = 15.0
FEET_TO_METERS = 0.3048
GLIDE_SPEED_FACTOR = 0.75
MIN_GLIDE_AIRSPEED_MPS = 80.0
MAX_GLIDE_AIRSPEED_MPS = 220.0
TERRAIN_ELEVATION_M = 0.0     # Assumed terrain elevation above mean sea level
WIND_EAST_MPS = 0.0           # Nominal no-wind scenario
WIND_NORTH_MPS = 0.0
GMT_MINUS_THREE = timezone(timedelta(hours=-3))
PLANE_COLOR = "#dc2626"
AIRPORT_TYPES = {"small_airport", "medium_airport", "large_airport"}

TILE = 256
EARTH_R = 6378137.0
MAX_LAT = 85.0511287798
SUPABASE_PAGE_SIZE = 1000


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
# Ellipsoidal parameters of WGS84, consistent with src/lib/geo.ts.
WGS84_A = 6_378_137.0
WGS84_F = 1 / 298.257223563
WGS84_B = WGS84_A * (1 - WGS84_F)
EARTH_MEAN_RADIUS_M = 6_371_008.8


def geodesic_forward(lat: float, lon: float, bearing_deg: float,
                     distance_m: float) -> tuple[float, float]:
    """WGS84 direct geodesic, using Vincenty's method (no extra dependencies)."""
    if not all(map(math.isfinite, (lat, lon, bearing_deg, distance_m))) or distance_m < 0:
        raise ValueError("Invalid geodesic coordinates or distance")
    if distance_m == 0:
        return lat, lon

    alpha1 = math.radians(bearing_deg)
    phi1 = math.radians(lat)
    tan_u1 = (1 - WGS84_F) * math.tan(phi1)
    cos_u1 = 1 / math.sqrt(1 + tan_u1 * tan_u1)
    sin_u1 = tan_u1 * cos_u1
    sin_alpha1, cos_alpha1 = math.sin(alpha1), math.cos(alpha1)
    sigma1 = math.atan2(tan_u1, cos_alpha1)
    sin_alpha = cos_u1 * sin_alpha1
    cos_sq_alpha = 1 - sin_alpha * sin_alpha
    u_sq = cos_sq_alpha * (WGS84_A ** 2 - WGS84_B ** 2) / WGS84_B ** 2
    A = 1 + (u_sq / 16384) * (4096 + u_sq * (-768 + u_sq * (320 - 175 * u_sq)))
    B = (u_sq / 1024) * (256 + u_sq * (-128 + u_sq * (74 - 47 * u_sq)))

    sigma = distance_m / (WGS84_B * A)
    converged = False
    for _ in range(100):
        cos2_sigma_m = math.cos(2 * sigma1 + sigma)
        sin_sigma, cos_sigma = math.sin(sigma), math.cos(sigma)
        delta_sigma = B * sin_sigma * (cos2_sigma_m + (B / 4) * (
            cos_sigma * (-1 + 2 * cos2_sigma_m ** 2)
            - (B / 6) * cos2_sigma_m * (-3 + 4 * sin_sigma ** 2)
            * (-3 + 4 * cos2_sigma_m ** 2)))
        next_sigma = distance_m / (WGS84_B * A) + delta_sigma
        if abs(next_sigma - sigma) < 1e-12:
            sigma = next_sigma
            converged = True
            break
        sigma = next_sigma

    if not converged:
        # A safe spherical fallback for extreme inputs (not expected in aviation glides).
        delta = distance_m / EARTH_MEAN_RADIUS_M
        phi2 = math.asin(math.sin(phi1) * math.cos(delta) +
                         math.cos(phi1) * math.sin(delta) * cos_alpha1)
        lambda2 = math.radians(lon) + math.atan2(
            sin_alpha1 * math.sin(delta) * math.cos(phi1),
            math.cos(delta) - math.sin(phi1) * math.sin(phi2))
        return math.degrees(phi2), ((math.degrees(lambda2) + 540) % 360) - 180

    sin_sigma, cos_sigma = math.sin(sigma), math.cos(sigma)
    cos2_sigma_m = math.cos(2 * sigma1 + sigma)
    temp = sin_u1 * sin_sigma - cos_u1 * cos_sigma * cos_alpha1
    phi2 = math.atan2(
        sin_u1 * cos_sigma + cos_u1 * sin_sigma * cos_alpha1,
        (1 - WGS84_F) * math.sqrt(sin_alpha ** 2 + temp ** 2))
    lam = math.atan2(
        sin_sigma * sin_alpha1,
        cos_u1 * cos_sigma - sin_u1 * sin_sigma * cos_alpha1)
    C = (WGS84_F / 16) * cos_sq_alpha * (4 + WGS84_F * (4 - 3 * cos_sq_alpha))
    L = lam - (1 - C) * WGS84_F * sin_alpha * (
        sigma + C * sin_sigma * (cos2_sigma_m + C * cos_sigma *
                                  (-1 + 2 * cos2_sigma_m ** 2)))
    return math.degrees(phi2), ((lon + math.degrees(L) + 540) % 360) - 180


def geodesic_circle(lat: float, lon: float, radius_m: float,
                    points: int = 144) -> list[tuple[float, float]]:
    """Returns a WGS84 reach envelope as [(latitude, longitude), ...]."""
    if not math.isfinite(radius_m) or radius_m <= 0:
        return []
    return [geodesic_forward(lat, lon, 360 * i / points, radius_m)
            for i in range(points)]


def _finite_float(value) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def calculate_glide_estimate(point: dict) -> dict | None:
    """Reproduce the React 15:1 ideal glide calculation for a raw Supabase/CSV point.

    Raw `altitude` is in FEET (geometric altitude above sea level) and is
    converted exactly once here. `speed` is assumed to be in m/s, as in React.
    Terrain elevation = 0 m and no wind: the footprint is centered on the point.
    No 45-degree sector is included; this is NOT an impact probability region.
    """
    lat = _finite_float(point.get("lat"))
    lon = _finite_float(point.get("lon"))
    altitude_ft = _finite_float(point.get("altitude"))
    speed = _finite_float(point.get("speed"))
    heading = _finite_float(point.get("heading"))
    if any(value is None for value in (lat, lon, altitude_ft, speed, heading)):
        return None
    if not (-89.9 <= lat <= 89.9 and -180 <= lon <= 180) or speed <= 0:
        return None

    altitude_m = altitude_ft * FEET_TO_METERS
    height_above_terrain_m = max(0.0, altitude_m - TERRAIN_ELEVATION_M)
    if height_above_terrain_m == 0:
        return None

    airspeed_proxy_mps = min(MAX_GLIDE_AIRSPEED_MPS,
                             max(MIN_GLIDE_AIRSPEED_MPS, speed * GLIDE_SPEED_FACTOR))
    reach_m = height_above_terrain_m * GLIDE_RATIO
    glide_time_s = reach_m / airspeed_proxy_mps

    # React models wind as zero. Retain the nominal drift calculation to match it.
    drift_east_m = WIND_EAST_MPS * glide_time_s
    drift_north_m = WIND_NORTH_MPS * glide_time_s
    drift_m = math.hypot(drift_east_m, drift_north_m)
    drift_bearing = (math.degrees(math.atan2(drift_east_m, drift_north_m)) + 360) % 360
    center_lat, center_lon = geodesic_forward(lat, lon, drift_bearing, drift_m)

    return {
        "circle": geodesic_circle(center_lat, center_lon, reach_m),
        "reach_km": reach_m / 1_000,
        "glide_time_min": glide_time_s / 60,
        "area_km2": math.pi * (reach_m / 1_000) ** 2,
        "altitude_m": altitude_m,
        "height_above_terrain_m": height_above_terrain_m,
    }


def merc(lat, lon):
    """WGS84 -> Web Mercator meters (vectorised)."""
    lat = np.clip(np.asarray(lat, float), -MAX_LAT, MAX_LAT)
    lon = np.asarray(lon, float)
    x = EARTH_R * np.radians(lon)
    y = EARTH_R * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))
    return x, y


# --------------------------------------------------------------------------
# Data loading and timestamp handling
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


def timestamp_to_seconds(timestamp) -> float | None:
    """Convert Unix seconds, milliseconds, microseconds, or nanoseconds to seconds."""
    try:
        value = float(timestamp)
    except (TypeError, ValueError, OverflowError):
        return None

    if not math.isfinite(value):
        return None

    # Approximate current Unix timestamp magnitudes:
    # seconds      ~1e9
    # milliseconds ~1e12
    # microseconds ~1e15
    # nanoseconds  ~1e18
    magnitude = abs(value)
    if magnitude >= 1e18:
        value /= 1e9
    elif magnitude >= 1e15:
        value /= 1e6
    elif magnitude >= 1e12:
        value /= 1e3

    return value


def format_unix_timestamp(timestamp) -> str:
    """Format a Unix timestamp as HH:MM DD/MM/YYYY (GMT-3, 24-hour clock)."""
    seconds = timestamp_to_seconds(timestamp)
    if seconds is None:
        return "Timestamp unavailable"

    try:
        return datetime.fromtimestamp(seconds, tz=GMT_MINUS_THREE).strftime("%H:%M %d/%m/%Y")
    except (OverflowError, OSError, ValueError):
        return "Timestamp unavailable"


def _row_id_sort_key(row: dict) -> float:
    """Numeric ID used only as a deterministic tie-breaker for equal timestamps."""
    try:
        return float(row.get("id"))
    except (TypeError, ValueError, OverflowError):
        return float("-inf")


def find_latest_trajectory(rows: list[dict]) -> dict:
    """Return the trajectory row containing the globally latest timestamp.

    Every timestamp in every row is examined. Database IDs are not used to
    determine which trajectory is latest; they are only a tie-breaker when two
    points have exactly the same timestamp.
    """
    latest_row = None
    latest_seconds = float("-inf")
    latest_row_id = float("-inf")
    valid_points = 0

    for row in rows:
        try:
            points = parse_trajectory(row.get("trajectory"))
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            print(
                f"warning: skipping invalid trajectory JSON for row id={row.get('id')}: {exc}",
                file=sys.stderr,
            )
            continue

        if not isinstance(points, list):
            continue

        for point in points:
            if not isinstance(point, dict):
                continue

            seconds = timestamp_to_seconds(point.get("timestamp"))
            if seconds is None:
                continue

            valid_points += 1
            row_id = _row_id_sort_key(row)
            if seconds > latest_seconds or (
                seconds == latest_seconds and row_id > latest_row_id
            ):
                latest_row = row
                latest_seconds = seconds
                latest_row_id = row_id

    if latest_row is None:
        sys.exit("No valid Unix timestamps were found in any trajectory.")

    print(
        f"latest point found after checking {len(rows)} trajectories and "
        f"{valid_points} timestamped points: "
        f"{format_unix_timestamp(latest_seconds)} GMT-3 "
        f"(trajectory id={latest_row.get('id')})"
    )
    return latest_row


def _supabase_headers() -> dict:
    headers = {}
    key = os.environ.get("VITE_SUPABASE_API_KEY") or os.environ.get("SUPABASE_API_KEY")
    auth = os.environ.get("VITE_SUPABASE_AUTHORIZATION") or os.environ.get("SUPABASE_AUTHORIZATION")
    if key:
        headers["apikey"] = key
    if auth:
        headers["Authorization"] = f"Bearer {auth}"
    return headers


def fetch_all_supabase_trajectories() -> list[dict]:
    """Fetch all trajectory rows using PostgREST range pagination."""
    url = os.environ.get("VITE_SUPABASE_URL") or os.environ.get("SUPABASE_URL")
    if not url:
        sys.exit("VITE_SUPABASE_URL is not set (put it in the environment or a .env file).")

    endpoint = f"{url.rstrip('/')}/rest/v1/trajectory"
    base_headers = _supabase_headers()
    all_rows: list[dict] = []
    offset = 0

    while True:
        page_headers = {
            **base_headers,
            "Range-Unit": "items",
            "Range": f"{offset}-{offset + SUPABASE_PAGE_SIZE - 1}",
            "Prefer": "count=exact",
        }
        response = requests.get(
            endpoint,
            params={"select": "*", "order": "id.asc"},
            headers=page_headers,
            timeout=60,
        )
        response.raise_for_status()
        page = response.json()
        if not isinstance(page, list):
            sys.exit("Supabase returned an unexpected response for the trajectory table.")
        if not page:
            break

        all_rows.extend(page)
        offset += len(page)

        # Content-Range normally looks like "0-999/2345". Reading the total
        # also handles projects whose configured maximum page size is below
        # SUPABASE_PAGE_SIZE.
        content_range = response.headers.get("Content-Range", "")
        total_match = re.search(r"/(\d+)$", content_range)
        if total_match:
            total_rows = int(total_match.group(1))
            if offset >= total_rows:
                break
        elif len(page) < SUPABASE_PAGE_SIZE:
            # Fallback for servers that do not return a numeric Content-Range.
            break

    if not all_rows:
        sys.exit("The trajectory table returned no rows.")

    print(f"loaded {len(all_rows)} trajectory rows from Supabase")
    return all_rows


def fetch_latest_supabase() -> dict:
    """Find the trajectory containing the latest point across the whole table."""
    return find_latest_trajectory(fetch_all_supabase_trajectories())


def fetch_latest_csv(path: str) -> dict:
    """Find the trajectory containing the latest point across every CSV row."""
    csv.field_size_limit(sys.maxsize)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{path} has no rows.")
    if "trajectory" not in rows[0]:
        sys.exit(f"{path} has no 'trajectory' column.")
    return find_latest_trajectory(rows)


def split_trajectory(row: dict):
    """Port of normalizePlanes(): route = pred False, predicted = pred True."""
    points = []
    for point in parse_trajectory(row.get("trajectory")):
        if not isinstance(point, dict):
            continue
        if timestamp_to_seconds(point.get("timestamp")) is not None:
            points.append(point)

    # Normalize timestamp units before sorting so seconds and millisecond
    # values are comparable even if a trajectory contains mixed formats.
    route = sorted(
        (point for point in points if not point.get("pred")),
        key=lambda point: timestamp_to_seconds(point["timestamp"]),
    )
    predicted = sorted(
        (point for point in points if point.get("pred")),
        key=lambda point: timestamp_to_seconds(point["timestamp"]),
    )
    return route, predicted


def format_icao_callsign(row: dict) -> str:
    """Create the ICAO24-CALLSIGN label for the selected trajectory."""
    icao = row.get("icao24") or row.get("icao") or "UNKNOWN"
    callsign = row.get("callsign") or "UNKNOWN"
    return f"{str(icao).strip().upper()} - {str(callsign).strip()}"


def load_origin_airport(csv_path: str, lat: float, lon: float, delta: float = 0.2):
    """First airport within +/- delta degrees of the first route point (as in the app)."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("type") not in AIRPORT_TYPES:
                continue
            try:
                airport_lat = float(row["latitude_deg"])
                airport_lon = float(row["longitude_deg"])
            except (KeyError, ValueError, TypeError):
                continue
            if abs(airport_lat - lat) <= delta and abs(airport_lon - lon) <= delta:
                return airport_lat, airport_lon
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
    session = requests.Session()
    session.headers["User-Agent"] = "latest-trajectory-plotter/1.0"

    def get(xy):
        x, y = xy
        try:
            response = session.get(TILE_URL.format(z=z, x=x % n, y=y), timeout=15)
            response.raise_for_status()
            return Image.open(io.BytesIO(response.content)).convert("RGB")
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=8) as executor:
        tiles = list(executor.map(get, coords))
    ok = sum(tile is not None for tile in tiles)
    if ok == 0:
        return None
    if ok < len(tiles):
        print(f"warning: {len(tiles) - ok}/{len(tiles)} map tiles failed to download",
              file=sys.stderr)

    mosaic = Image.new("RGB", ((x1 - x0 + 1) * TILE, (y1 - y0 + 1) * TILE), (234, 234, 234))
    for (x, y), tile in zip(coords, tiles):
        if tile is not None:
            mosaic.paste(tile, ((x - x0) * TILE, (y - y0) * TILE))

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
    vertices = np.array([
        (0.0, 1.00), (0.09, 0.70), (0.10, 0.25), (0.95, -0.15), (0.95, -0.32),
        (0.10, -0.12), (0.08, -0.62), (0.34, -0.80), (0.34, -0.92), (0.0, -0.84),
        (-0.34, -0.92), (-0.34, -0.80), (-0.08, -0.62), (-0.10, -0.12),
        (-0.95, -0.32), (-0.95, -0.15), (-0.10, 0.25), (-0.09, 0.70),
    ])
    angle = math.radians(-heading_deg)  # clockwise
    rotation = np.array([
        [math.cos(angle), -math.sin(angle)],
        [math.sin(angle), math.cos(angle)],
    ])
    return MPath(
        np.vstack([vertices @ rotation.T, vertices[:1] @ rotation.T]),
        [MPath.MOVETO] + [MPath.LINETO] * (len(vertices) - 1) + [MPath.CLOSEPOLY],
    )


def draw_airport_pin(ax, x, y, px_scale):
    """Blue pin with white outline (icons.ts airportIcon), anchored at its tip."""
    h = 28 * px_scale * 0.72  # points
    s = h / 40.0
    # pin outline, original viewBox 32x40, tip at (16, 37.5)
    t = np.linspace(0, 1, 40)
    circle = [(16 + 15 * math.cos(math.pi * k), 16 - 15 * math.sin(math.pi * k))
              for k in t]
    body = circle + [(16.6, 37.5), (16, 38.5), (15.4, 37.5)]
    points = np.array([((px - 16) * s, (37.5 - py) * s) for px, py in body])
    path = MPath(
        np.vstack([points, points[:1]]),
        [MPath.MOVETO] + [MPath.LINETO] * (len(points) - 1) + [MPath.CLOSEPOLY],
    )
    ax.scatter([x], [y], marker=path, s=(2 * h) ** 2, c="#3b82f6",
               edgecolors="white", linewidths=1.5 * px_scale * 0.72, zorder=6)


# --------------------------------------------------------------------------
# Main rendering
# --------------------------------------------------------------------------
def render(row: dict, out_path: str, width: int, height: int, scale: float,
           airports_csv: str | None, pad: float) -> None:
    route, predicted = split_trajectory(row)
    if not route:
        sys.exit(f"Trajectory id={row.get('id')} has no traveled (pred=false) points.")

    last_traveled = route[-1]
    all_points = route + predicted
    latest_point = max(all_points, key=lambda point: timestamp_to_seconds(point["timestamp"]))
    timestamp_label = format_unix_timestamp(latest_point["timestamp"]) + " GMT-3"
    icao_callsign_label = format_icao_callsign(row)
    # Same point as the red aircraft marker; no effect from future predicted points.
    glide = calculate_glide_estimate(last_traveled)
    area = glide["circle"] if glide is not None else []
    if glide is None:
        print("warning: missing/invalid altitude, speed or heading at the last real "
              "point; no glide area will be drawn", file=sys.stderr)
    else:
        print(f"15:1 glide reach: {glide['reach_km']:.1f} km; "
              f"theoretical footprint: {glide['area_km2']:.0f} km²; "
              f"flight time: {glide['glide_time_min']:.1f} min "
              "(terrain=0 m, wind=0)")

    # ---- everything in mercator meters
    route_x, route_y = merc(
        [point["lat"] for point in route],
        [point["lon"] for point in route],
    )
    if predicted:
        predicted_x, predicted_y = merc(
            [point["lat"] for point in predicted],
            [point["lon"] for point in predicted],
        )
    else:
        predicted_x, predicted_y = np.array([]), np.array([])
    if area:
        area_x, area_y = merc([point[0] for point in area],
                              [point[1] for point in area])
    else:
        area_x, area_y = np.array([]), np.array([])

    origin = None
    if airports_csv:
        origin = load_origin_airport(airports_csv, route[0]["lat"], route[0]["lon"])
    if origin:
        origin_x, origin_y = merc(*origin)

    all_x = np.concatenate([route_x, predicted_x, area_x])
    all_y = np.concatenate([route_y, predicted_y, area_y])
    center_x = (all_x.min() + all_x.max()) / 2
    center_y = (all_y.min() + all_y.max()) / 2
    # Avoid zero/near-zero extent for a single-point route without a valid altitude.
    map_width = max(1_000.0, (all_x.max() - all_x.min()) * (1 + 2 * pad))
    map_height = max(1_000.0, (all_y.max() - all_y.min()) * (1 + 2 * pad))
    aspect = width / height
    if map_width / map_height < aspect:
        map_width = map_height * aspect
    else:
        map_height = map_width / aspect
    xmin, xmax = center_x - map_width / 2, center_x + map_width / 2
    ymin, ymax = center_y - map_height / 2, center_y + map_height / 2

    # ---- figure with a single axes filling the whole canvas (no decorations)
    dpi = 100
    fig = plt.figure(figsize=(width * scale / dpi, height * scale / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_facecolor("#eaeaea")

    basemap = fetch_basemap(xmin, ymin, xmax, ymax, width)
    if basemap is None:
        print("warning: could not download basemap tiles; using a plain background.",
              file=sys.stderr)
    else:
        image, (left, right, bottom, top) = basemap
        ax.imshow(image, extent=(left, right, bottom, top),
                  interpolation="bilinear", zorder=0, aspect="auto")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

    pt = 0.72 * scale  # CSS px -> points at our render scale

    # Nominal geodesic 15:1 footprint, without the old illustrative +/-45° sector.
    if area:
        ax.add_patch(Polygon(
            np.column_stack([area_x, area_y]),
            closed=True,
            facecolor=matplotlib.colors.to_rgba(AREA_FILL_COLOR, AREA_FILL_OPACITY),
            edgecolor=AREA_COLOR,
            linewidth=AREA_WEIGHT * pt,
            linestyle=(0, (8, 5)),
            zorder=2,
        ))

    # predicted route (dashed gray)
    if len(predicted) > 0:
        ax.plot(
            predicted_x,
            predicted_y,
            color=PRED_COLOR,
            alpha=PRED_OPACITY,
            linewidth=PRED_WEIGHT * pt,
            dashes=(PRED_DASH[0] / PRED_WEIGHT, PRED_DASH[1] / PRED_WEIGHT),
            dash_capstyle="butt",
            solid_joinstyle="round",
            zorder=3,
        )

    # traveled route (solid blue)
    ax.plot(
        route_x,
        route_y,
        color=TRAVELED_COLOR,
        alpha=TRAVELED_OPACITY,
        linewidth=TRAVELED_WEIGHT * pt,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=4,
    )

    if origin:
        draw_airport_pin(ax, origin_x, origin_y, scale)

    # red plane at the latest traveled position
    heading = float(last_traveled.get("heading") or 0)
    ax.scatter(
        [route_x[-1]],
        [route_y[-1]],
        marker=plane_marker(heading),
        s=(36 * 1.1 * pt) ** 2,
        c=PLANE_COLOR,
        edgecolors="black",
        linewidths=1.2 * pt,
        zorder=7,
    )

    # Two larger labels in the bottom-right corner of the complete image.
    # The ICAO24/callsign box sits directly above the timestamp box.
    label_box = {
        "boxstyle": "round,pad=0.55",
        "facecolor": "white",
        "edgecolor": "#1f2937",
        "linewidth": 1.2 * pt,
        "alpha": 0.93,
    }
    fig.text(
        0.985,
        0.105,
        icao_callsign_label,
        ha="right",
        va="bottom",
        fontsize=15 * scale,
        color="#111827",
        bbox=label_box,
        zorder=10,
    )
    fig.text(
        0.985,
        0.025,
        timestamp_label,
        ha="right",
        va="bottom",
        fontsize=16 * scale,
        color="#111827",
        bbox=label_box,
        zorder=10,
    )

    # Write to a temp file then rename, so readers never see a half-written PNG.
    tmp_path = f"{out_path}.tmp.png"
    fig.savefig(tmp_path, dpi=dpi, facecolor="#eaeaea")
    os.replace(tmp_path, out_path)
    plt.close(fig)
    print(
        f"saved {out_path}  (trajectory id={row.get('id')}, "
        f"icao={row.get('icao24') or row.get('icao')}, "
        f"callsign={row.get('callsign')}, "
        f"{len(route)} traveled / {len(predicted)} predicted points)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("-o", "--output", default="latest_trajectory.png")
    ap.add_argument("--csv", help="read all trajectories from a CSV backup instead of Supabase")
    ap.add_argument("--airports", help="airports.csv (OurAirports format) to draw the origin airport pin")
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--width", type=int, default=1400, help="map width in CSS-like px (default 1400)")
    ap.add_argument("--height", type=int, default=900)
    ap.add_argument("--scale", type=float, default=2.0, help="output pixel ratio (default 2 -> 2800x1800)")
    ap.add_argument(
        "--interval",
        type=float,
        default=0,
        help="seconds between runs; 0 (default) = run once and exit. "
             "Use 300 to query Supabase and rebuild the image every 5 minutes",
    )
    ap.add_argument("--padding", type=float, default=0.15, help="extra margin around the data (fraction)")
    args = ap.parse_args()

    load_env_file(Path(args.env_file))

    def run_once() -> None:
        selected_row = fetch_latest_csv(args.csv) if args.csv else fetch_latest_supabase()
        render(
            selected_row,
            args.output,
            args.width,
            args.height,
            args.scale,
            args.airports,
            args.padding,
        )

    if args.interval <= 0:
        run_once()
        return

    output_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(output_dir, exist_ok=True)
    print(f"running every {args.interval:g}s -> {args.output}", flush=True)
    while True:
        started = time.monotonic()
        try:
            run_once()
        except (Exception, SystemExit) as exc:  # keep looping; the previous PNG stays in place
            print(
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] run failed: {exc!r}",
                file=sys.stderr,
                flush=True,
            )
        # fixed cadence: subtract the time the run itself took
        time.sleep(max(0.0, args.interval - (time.monotonic() - started)))


if __name__ == "__main__":
    main()
