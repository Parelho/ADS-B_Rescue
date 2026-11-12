import argparse
import csv
import math
import gc
import glob
import json
import os
import re
import time
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyModeS as pms
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from supabase import create_client, Client


# These settings follow the prediction notebook. Predictions are generated at
# 10-second intervals and extend N_PREDICTED_STEPS beyond the latest real position.
N_PREDICTED_STEPS = 1
STEP_SECONDS = 10
MAX_TRAINING_SAMPLES = 1_000_000

# A position only receives velocity metadata when a same-flight velocity sample
# is within this many seconds. Increase this after testing if needed.
MAX_VELOCITY_TIME_DIFF_SECONDS = 60
KNOTS_PER_METER_PER_SECOND = 1.9438444924406
EARTH_RADIUS_METERS = 6_371_000.0
DEFAULT_BACKUP_INPUT = "adsb_backup.csv"
DEFAULT_BACKUP_OUTPUT = "./react_app/public/trajectory_backup.csv"

def fetch_all_rows(table_name):
    all_data = []
    page_size = 1000
    start = 0

    while True:
        response = (
            supabase.table(table_name)
            .select("*")
            .gte("timestamp", int(time.time()) - (24 * 60 * 60))
            .eq("used", False)
            .range(start, start + page_size - 1)
            .execute()
        )

        data = response.data
        if not data:
            break

        all_data.extend(data)
        start += page_size

    return all_data


def fetch_all_table_rows(table_name, get_timestamp = True):
    """Fetch every row from a table, with pagination (without filtering by used)."""
    all_data = []
    page_size = 1000
    start = 0

    while True:
        if get_timestamp:
            response = (
                supabase.table(table_name)
                .select("*")
                .gte("timestamp", int(time.time()) - (24 * 60 * 60))
                .range(start, start + page_size - 1)
                .execute()
            )
        else:
            response = (
                supabase.table(table_name)
                .select("*")
                .range(start, start + page_size - 1)
                .execute()
            )
        data = response.data or []
        if not data:
            break
        all_data.extend(data)
        start += len(data)
        if len(data) < page_size:
            break

    return all_data


def _read_training_csv(path):
    """Read only columns required by the notebook's trajectory model."""
    try:
        columns = list(pd.read_csv(path, nrows=0).columns)
    except Exception as exc:
        print(f"Skipping training CSV {path}: could not read header ({exc})")
        return None

    aliases = {
        "icao24": ("icao24", "icao"),
        "callsign": ("callsign",),
        "time": ("time", "timestamp"),
        "lat": ("lat", "latitude"),
        "lon": ("lon", "longitude"),
    }
    selected = {}
    for target, options in aliases.items():
        source = next((name for name in options if name in columns), None)
        if source is None:
            print(f"Skipping training CSV {path}: missing required {target} column")
            return None
        selected[source] = target

    try:
        frame = pd.read_csv(path, usecols=list(selected.keys()), low_memory=False)
    except Exception as exc:
        print(f"Skipping training CSV {path}: could not read data ({exc})")
        return None

    return frame.rename(columns=selected)[["icao24", "callsign", "time", "lat", "lon"]]


def _make_training_xy(frame):
    """Build position-rate targets using speed and circular heading features.

    Training speed is derived from consecutive positions and converted to knots,
    matching the unit returned by pyModeS for ADS-B ground speed. The target is
    latitude/longitude change per second, so inference can scale it to STEP_SECONDS.
    """
    frame = frame.sort_values(["icao24", "callsign", "time"]).reset_index(drop=True)
    grouped = frame.groupby(["icao24", "callsign"], sort=False)
    derived = frame.assign(
        prev_lat=grouped["lat"].shift(1),
        prev_lon=grouped["lon"].shift(1),
        next_lat=grouped["lat"].shift(-1),
        next_lon=grouped["lon"].shift(-1),
        next_time=grouped["time"].shift(-1),
        dt_prev=grouped["time"].diff(),
    )
    derived["dt_next"] = derived["next_time"] - derived["time"]
    derived = derived.dropna(subset=[
        "lat", "lon", "prev_lat", "prev_lon", "next_lat", "next_lon",
        "dt_prev", "dt_next",
    ])
    derived = derived[(derived["dt_prev"] > 0) & (derived["dt_next"] > 0)]

    if derived.empty:
        raise ValueError("Training CSVs did not contain consecutive positions with increasing timestamps")

    lat1 = np.radians(derived["prev_lat"].to_numpy(dtype=np.float64))
    lon1 = np.radians(derived["prev_lon"].to_numpy(dtype=np.float64))
    lat2 = np.radians(derived["lat"].to_numpy(dtype=np.float64))
    lon2 = np.radians(derived["lon"].to_numpy(dtype=np.float64))
    dlat = lat2 - lat1
    dlon = np.radians(((np.degrees(lon2 - lon1) + 180.0) % 360.0) - 180.0)

    haversine_a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    )
    central_angle = 2.0 * np.arcsin(np.sqrt(np.clip(haversine_a, 0.0, 1.0)))
    distance_meters = EARTH_RADIUS_METERS * central_angle
    speed_knots = (
        distance_meters / derived["dt_prev"].to_numpy(dtype=np.float64)
    ) * KNOTS_PER_METER_PER_SECOND

    # Initial bearing from the previous position to the current one. Encoding
    # heading as sine/cosine avoids the discontinuity between 359 and 0 degrees.
    bearing_y = np.sin(dlon) * np.cos(lat2)
    bearing_x = (
        np.cos(lat1) * np.sin(lat2)
        - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    )
    heading_radians = np.arctan2(bearing_y, bearing_x)

    X = np.column_stack((
        derived["lat"].to_numpy(dtype=np.float64),
        derived["lon"].to_numpy(dtype=np.float64),
        speed_knots,
        np.sin(heading_radians),
        np.cos(heading_radians),
    ))

    next_delta_lon = (
        (derived["next_lon"].to_numpy(dtype=np.float64)
         - derived["lon"].to_numpy(dtype=np.float64) + 180.0) % 360.0
    ) - 180.0
    next_dt = derived["dt_next"].to_numpy(dtype=np.float64)
    y = np.column_stack((
        (derived["next_lat"].to_numpy(dtype=np.float64)
         - derived["lat"].to_numpy(dtype=np.float64)) / next_dt,
        next_delta_lon / next_dt,
    ))

    finite = np.isfinite(X).all(axis=1) & np.isfinite(y).all(axis=1)
    X, y = X[finite], y[finite]
    if len(X) == 0:
        raise ValueError("No finite speed/heading training samples could be generated")
    return X, y


def train_prediction_model():
    """Load training data and fit the model once, before processing messages."""
    csv_paths = glob.glob("data/*.csv")
    if not csv_paths:
        raise FileNotFoundError(
            "No training CSV files found. Put notebook-compatible CSVs in a data/ folder "
            "or set up the training CSVs before enabling trajectory prediction."
        )

    print(f"Loading prediction training data from {len(csv_paths)} CSV file(s)...")
    frames = []
    for path in csv_paths:
        frame = _read_training_csv(path)
        if frame is not None and not frame.empty:
            frames.append(frame)

    if not frames:
        raise ValueError(
            "No training CSV had the required columns: icao24/callsign/time/lat/lon "
            "(or the supported aliases icao/timestamp/latitude/longitude)."
        )

    training_df = pd.concat(frames, ignore_index=True)
    del frames

    # Keep only valid records used by the model; unrelated columns in source
    # CSVs (e.g. trajectory exports) are intentionally not used.
    raw_time = training_df["time"].copy()
    numeric_time = pd.to_numeric(raw_time, errors="coerce")
    if numeric_time.isna().any():
        parsed_time = pd.to_datetime(raw_time, utc=True, errors="coerce")
        parsed_seconds = parsed_time.astype("int64").where(parsed_time.notna(), np.nan) / 1e9
        numeric_time = numeric_time.fillna(parsed_seconds)
    training_df["time"] = numeric_time

    for col in ("lat", "lon"):
        training_df[col] = pd.to_numeric(training_df[col], errors="coerce")
    training_df["icao24"] = training_df["icao24"].astype("string").str.strip()
    training_df["callsign"] = training_df["callsign"].astype("string").str.strip()
    training_df = training_df.dropna(subset=["icao24", "callsign", "time", "lat", "lon"])
    training_df = training_df[
        (training_df["lat"].between(-90, 90)) &
        (training_df["lon"].between(-180, 180))
    ]
    training_df = training_df.drop_duplicates(
        subset=["icao24", "callsign", "time", "lat", "lon"]
    )

    if training_df.empty:
        raise ValueError("No valid training positions remain after cleaning the CSV files")

    X, y = _make_training_xy(training_df)
    print(f"Prepared {len(X):,} training transitions; fitting scaler and model...")

    scaler = StandardScaler()
    scaler.fit(X)

    sample_count = min(MAX_TRAINING_SAMPLES, len(X))
    sample_indices = np.random.default_rng(42).choice(
        len(X), size=sample_count, replace=False
    )
    model = RandomForestRegressor(
        n_estimators=100,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(scaler.transform(X[sample_indices]), y[sample_indices])

    print(f"Prediction model ready (trained on {sample_count:,} sampled transitions).")
    del training_df, X, y, sample_indices
    gc.collect()
    return model, scaler


def _is_predicted_point(point):
    value = point.get("pred", False)
    return value is True or (isinstance(value, str) and value.strip().lower() in {"true", "1", "yes"})


def _number(value):
    try:
        result = float(value)
        return result if np.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def normalize_icao(value):
    """Normalize ICAO24 identifiers to uppercase."""
    if value is None:
        return None

    value = str(value).strip()
    return value.upper() if value else None


def normalize_callsign(value):
    """Normalize callsigns for reliable (ICAO, callsign) joins."""
    if value is None:
        return None
    value = str(value).strip()
    return value.upper() if value else None


def build_velocity_index(velocity_rows):
    """Index valid velocity rows by aircraft/flight and timestamp.

    Duplicate timestamps prefer a real sample over a predicted one. A separate
    timestamp set is retained so prediction can repair missing predicted velocity
    rows even when the position forecast already exists.
    """
    grouped = defaultdict(dict)
    predicted_timestamps = defaultdict(set)

    for row in velocity_rows:
        icao = normalize_icao(row.get("icao") or row.get("icao24"))
        callsign = normalize_callsign(row.get("callsign"))
        timestamp = _number(row.get("timestamp"))
        speed = _number(row.get("speed"))
        heading = _number(row.get("heading"))
        if not icao or not callsign or timestamp is None or speed is None or heading is None:
            continue
        if speed < 0:
            continue

        # Airspeed (AS/TAS) and magnetic heading cannot be used directly to
        # project ground position. Prefer ADS-B ground speed and ground track.
        speed_type = str(row.get("speed_type") or "").strip().upper()
        if speed_type in {"AS", "TAS", "AIRSPEED"}:
            continue

        timestamp = int(timestamp)
        key = (icao, callsign)
        is_predicted = _is_predicted_point(row)
        if is_predicted:
            predicted_timestamps[key].add(timestamp)

        normalized = dict(row)
        normalized.update({
            "icao": icao,
            "callsign": callsign,
            "timestamp": timestamp,
            "speed": float(speed),
            "heading": float(heading) % 360.0,
            "pred": is_predicted,
        })

        current = grouped[key].get(timestamp)
        if current is None or (_is_predicted_point(current) and not is_predicted):
            grouped[key][timestamp] = normalized

    index = {}
    for key, rows_by_timestamp in grouped.items():
        records = [rows_by_timestamp[ts] for ts in sorted(rows_by_timestamp)]
        timestamps = [record["timestamp"] for record in records]
        index[key] = (timestamps, records)

    return index, predicted_timestamps


def find_nearest_velocity(velocity_index, icao, callsign, timestamp):
    """Find the closest velocity sample for a flight within the configured limit."""
    key = (normalize_icao(icao), normalize_callsign(callsign))
    target_timestamp = _number(timestamp)
    if not all(key) or target_timestamp is None:
        return None

    bucket = velocity_index.get(key)
    if not bucket:
        return None

    timestamps, records = bucket
    target_timestamp = int(target_timestamp)
    index = bisect_left(timestamps, target_timestamp)
    candidate_indices = []
    if index > 0:
        candidate_indices.append(index - 1)
    if index < len(records):
        candidate_indices.append(index)
    if not candidate_indices:
        return None

    best = min(
        (records[i] for i in candidate_indices),
        key=lambda row: (
            abs(row["timestamp"] - target_timestamp),
            _is_predicted_point(row),
        ),
    )
    if abs(best["timestamp"] - target_timestamp) > MAX_VELOCITY_TIME_DIFF_SECONDS:
        return None
    return best


def calculate_speed_heading(lat1, lon1, lat2, lon2, duration_seconds):
    """Calculate ground speed (knots) and initial track (degrees) between points."""
    if duration_seconds <= 0:
        return None, None

    phi1 = math.radians(float(lat1))
    phi2 = math.radians(float(lat2))
    delta_phi = phi2 - phi1
    delta_lon_degrees = ((float(lon2) - float(lon1) + 180.0) % 360.0) - 180.0
    delta_lambda = math.radians(delta_lon_degrees)

    haversine_a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    )
    central_angle = 2.0 * math.asin(math.sqrt(min(1.0, max(0.0, haversine_a))))
    distance_meters = EARTH_RADIUS_METERS * central_angle
    speed_knots = distance_meters / duration_seconds * KNOTS_PER_METER_PER_SECOND

    bearing_y = math.sin(delta_lambda) * math.cos(phi2)
    bearing_x = (
        math.cos(phi1) * math.sin(phi2)
        - math.sin(phi1) * math.cos(phi2) * math.cos(delta_lambda)
    )
    heading = math.degrees(math.atan2(bearing_y, bearing_x)) % 360.0
    return speed_knots, heading


def attach_velocity_to_points(points, icao, callsign, velocity_index):
    """Add the nearest speed/heading pair to each point, or None when too old."""
    for point in points:
        velocity = find_nearest_velocity(
            velocity_index, icao, callsign, point.get("timestamp")
        )
        point["speed"] = velocity["speed"] if velocity else None
        point["heading"] = velocity["heading"] if velocity else None


def _is_complete_trajectory_point(point):
    """Return True only when every field exported in a trajectory point is valid.

    This mirrors the SQL trajectory filter: lat, lon, altitude, timestamp,
    speed, heading, and pred must all be present. Numeric fields must also be
    finite, so NaN/Infinity values cannot leak into the JSON embedded in CSV.
    """
    required_fields = (
        "lat", "lon", "altitude", "timestamp", "speed", "heading", "pred"
    )
    if not isinstance(point, dict):
        return False

    if any(field not in point or point[field] is None for field in required_fields):
        return False

    for field in ("lat", "lon", "altitude", "timestamp", "speed", "heading"):
        if _number(point[field]) is None:
            return False

    return True


def filter_incomplete_local_trajectories(trajectory_rows, stage="CSV export"):
    """Drop points with any missing/invalid trajectory field and empty flights."""
    total_points = 0
    kept_points = 0
    filtered_rows = []
    removed_empty_trajectories = 0

    for row in trajectory_rows:
        points = row.get("trajectory") or []
        total_points += len(points)
        complete_points = [
            point for point in points
            if _is_complete_trajectory_point(point)
        ]
        kept_points += len(complete_points)

        if not complete_points:
            removed_empty_trajectories += 1
            continue

        row["trajectory"] = complete_points
        filtered_rows.append(row)

    # Keep IDs contiguous after removing flights with no complete points.
    for row_id, row in enumerate(filtered_rows, start=1):
        row["id"] = row_id

    trajectory_rows[:] = filtered_rows
    dropped_points = total_points - kept_points
    print(
        f"Trajectory completeness filter ({stage}): kept {kept_points:,}/{total_points:,} "
        f"point(s), dropped {dropped_points:,} incomplete point(s), and removed "
        f"{removed_empty_trajectories:,} empty trajectory/trajectories."
    )
    return dropped_points, removed_empty_trajectories


def predict_and_store_trajectories(model, scaler):
    """Forecast trajectories and persist matching predicted position/velocity rows."""
    trajectory_rows = fetch_all_table_rows("trajectory", get_timestamp=False)
    velocity_rows = fetch_all_table_rows("velocity_data")
    velocity_index, predicted_velocity_timestamps = build_velocity_index(velocity_rows)

    inserted_positions = 0
    inserted_velocities = 0
    skipped_count = 0

    for row in trajectory_rows:
        icao = normalize_icao(row.get("icao") or row.get("icao24"))
        callsign = str(row.get("callsign") or "").strip()
        key = (icao, normalize_callsign(callsign))
        raw_trajectory = row.get("trajectory")

        if not icao or not callsign or raw_trajectory is None:
            skipped_count += 1
            continue

        if isinstance(raw_trajectory, str):
            try:
                points = json.loads(raw_trajectory)
            except (TypeError, json.JSONDecodeError):
                print(f"Skipping trajectory {icao}/{callsign}: malformed trajectory JSON")
                skipped_count += 1
                continue
        else:
            points = raw_trajectory

        if not isinstance(points, list):
            skipped_count += 1
            continue

        valid_points = []
        for point in points:
            if not isinstance(point, dict):
                continue
            lat = _number(point.get("lat"))
            lon = _number(point.get("lon"))
            timestamp = _number(point.get("timestamp"))
            if lat is None or lon is None or timestamp is None:
                continue
            normalized = dict(point)
            normalized["lat"] = lat
            normalized["lon"] = lon
            normalized["timestamp"] = int(timestamp)
            valid_points.append(normalized)

        real_points = sorted(
            (point for point in valid_points if not _is_predicted_point(point)),
            key=lambda point: point["timestamp"],
        )
        predicted_points = [point for point in valid_points if _is_predicted_point(point)]
        attach_velocity_to_points(real_points, icao, callsign, velocity_index)

        last_real = real_points[-1] if real_points else None
        last_velocity = (
            find_nearest_velocity(
                velocity_index, icao, callsign, last_real["timestamp"]
            ) if last_real else None
        )
        predicted_velocity_times = predicted_velocity_timestamps.get(key, set())

        forecast = _make_prediction_points(
            icao,
            callsign,
            real_points,
            predicted_points,
            predicted_velocity_times,
            last_velocity,
            model,
            scaler,
        )
        if forecast is None:
            skipped_count += 1
            continue

        predicted_position_rows, predicted_velocity_rows = forecast
        try:
            # Replace stale predictions in both tables as one logical forecast.
            supabase.table("position_data").delete().eq("icao", icao).eq(
                "callsign", callsign
            ).eq("pred", True).execute()
            supabase.table("velocity_data").delete().eq("icao", icao).eq(
                "callsign", callsign
            ).eq("pred", True).execute()

            supabase.table("position_data").insert(predicted_position_rows).execute()
            supabase.table("velocity_data").insert(predicted_velocity_rows).execute()

            inserted_positions += len(predicted_position_rows)
            inserted_velocities += len(predicted_velocity_rows)
            print(
                f"Stored {len(predicted_position_rows)} predicted position(s) and "
                f"{len(predicted_velocity_rows)} predicted velocity row(s) for "
                f"{icao}/{callsign} through timestamp "
                f"{predicted_position_rows[-1]['timestamp']}."
            )
        except Exception as exc:
            print(f"Failed to store forecast for {icao}/{callsign}: {exc}")

    print(
        f"Prediction pass finished: inserted {inserted_positions} predicted position(s), "
        f"{inserted_velocities} predicted velocity row(s); skipped {skipped_count} "
        "trajectory/trajectory issue(s)."
    )
    return inserted_positions, inserted_velocities


def enrich_database_trajectories_with_velocity():
    """Persist speed/heading in each trajectory JSON after the SQL rebuild."""
    trajectory_rows = fetch_all_table_rows("trajectory", get_timestamp=False)
    velocity_rows = fetch_all_table_rows("velocity_data")
    velocity_index, _ = build_velocity_index(velocity_rows)
    updated_count = 0

    for row in trajectory_rows:
        icao = normalize_icao(row.get("icao") or row.get("icao24"))
        callsign = str(row.get("callsign") or "").strip()
        raw_trajectory = row.get("trajectory")
        if not icao or not callsign or raw_trajectory is None:
            continue

        if isinstance(raw_trajectory, str):
            try:
                points = json.loads(raw_trajectory)
            except (TypeError, json.JSONDecodeError):
                print(f"Skipping velocity enrichment for {icao}/{callsign}: malformed JSON")
                continue
        else:
            points = raw_trajectory

        if not isinstance(points, list):
            continue

        attach_velocity_to_points(points, icao, callsign, velocity_index)
        try:
            supabase.table("trajectory").update({"trajectory": points}).eq(
                "id", row.get("id")
            ).execute()
            updated_count += 1
        except Exception as exc:
            print(f"Failed to enrich trajectory {icao}/{callsign} with velocity: {exc}")

    print(f"Added nearest speed/heading metadata to {updated_count} database trajectory row(s).")


def _make_prediction_points(
    icao,
    callsign,
    real_points,
    predicted_points,
    predicted_velocity_timestamps,
    last_velocity,
    model,
    scaler,
):
    """Return (predicted position rows, predicted velocity rows), or None."""
    if len(real_points) < 2 or last_velocity is None:
        return None

    last = real_points[-1]
    previous = next(
        (point for point in reversed(real_points[:-1])
         if point["timestamp"] < last["timestamp"]),
        None,
    )
    if previous is None:
        return None

    dt = last["timestamp"] - previous["timestamp"]
    if dt <= 0:
        return None

    speed = _number(last_velocity.get("speed"))
    heading = _number(last_velocity.get("heading"))
    if speed is None or heading is None or speed < 0:
        return None
    heading %= 360.0

    expected_timestamps = {
        last["timestamp"],
        *(last["timestamp"] + step * STEP_SECONDS
          for step in range(1, N_PREDICTED_STEPS + 1)),
    }
    existing_pred_position_timestamps = {
        point["timestamp"] for point in predicted_points
    }
    if (
        expected_timestamps.issubset(existing_pred_position_timestamps)
        and expected_timestamps.issubset(predicted_velocity_timestamps)
    ):
        return None

    cur_lat = last["lat"]
    cur_lon = last["lon"]
    heading_radians = math.radians(heading)
    heading_sin = math.sin(heading_radians)
    heading_cos = math.cos(heading_radians)

    predicted_position_rows = [{
        "icao": icao,
        "callsign": callsign,
        "lat": last["lat"],
        "lon": last["lon"],
        "altitude": last.get("altitude"),
        "timestamp": last["timestamp"],
        "pred": True,
    }]
    predicted_velocity_rows = [{
        "icao": icao,
        "callsign": callsign,
        "speed": int(round(speed)),
        "heading": int(round(heading)) % 360,
        "vertical_rate": (
            int(round(last_velocity["vertical_rate"]))
            if last_velocity.get("vertical_rate") is not None else None
        ),
        "speed_type": "GS",
        "timestamp": last["timestamp"],
        "pred": True,
    }]

    for step in range(1, N_PREDICTED_STEPS + 1):
        features = np.array([[
            cur_lat, cur_lon, speed, heading_sin, heading_cos,
        ]], dtype=np.float64)
        rate_lat, rate_lon = model.predict(scaler.transform(features))[0]
        previous_lat, previous_lon = cur_lat, cur_lon
        cur_lat += float(rate_lat) * STEP_SECONDS
        cur_lon += float(rate_lon) * STEP_SECONDS

        # Wrap longitude at the antimeridian; reject impossible latitude.
        cur_lon = ((cur_lon + 180.0) % 360.0) - 180.0
        if not np.isfinite(cur_lat) or not np.isfinite(cur_lon) or not -90 <= cur_lat <= 90:
            return None

        # Turn the model's predicted displacement into the velocity values stored
        # for this future point. Those values become the next step's model inputs.
        predicted_speed, predicted_heading = calculate_speed_heading(
            previous_lat, previous_lon, cur_lat, cur_lon, STEP_SECONDS
        )
        if predicted_speed is None or predicted_heading is None:
            return None
        speed = predicted_speed
        heading = predicted_heading
        heading_radians = math.radians(heading)
        heading_sin = math.sin(heading_radians)
        heading_cos = math.cos(heading_radians)

        timestamp = last["timestamp"] + step * STEP_SECONDS
        predicted_position_rows.append({
            "icao": icao,
            "callsign": callsign,
            "lat": cur_lat,
            "lon": cur_lon,
            "altitude": last.get("altitude"),
            "timestamp": timestamp,
            "pred": True,
        })
        predicted_velocity_rows.append({
            "icao": icao,
            "callsign": callsign,
            "speed": int(round(speed)),
            "heading": int(round(heading)) % 360,
            "vertical_rate": (
                int(round(last_velocity["vertical_rate"]))
                if last_velocity.get("vertical_rate") is not None else None
            ),
            "speed_type": "GS",
            "timestamp": timestamp,
            "pred": True,
        })

    return predicted_position_rows, predicted_velocity_rows


def expire_old_messages():
    """Mark unused messages older than 24 hours as expired."""
    cutoff_timestamp = int(time.time()) - 86400

    response = (
        supabase.table("raw_msg")
        .update({"used": True, "error": False})
        .eq("used", False)
        .lt("timestamp", cutoff_timestamp)
        .execute()
    )

    expired_count = len(response.data or [])
    print(f"Expired {expired_count} old messages (older than 24 hours).")


class ADSBClient:
    def __init__(self, backup_mode=False):
        super(ADSBClient, self).__init__()
        self.backup_mode = backup_mode
        self.callsigns = {}  # ICAO -> latest callsign
        self.buffers = {}    # ICAO -> decoded messages waiting for a callsign
        self.local_positions = []
        self.local_velocities = []
        self.status_counts = Counter()
        self.reason_counts = Counter()
        # Backup mode keeps the latest even/odd CPR position message for each
        # aircraft so positions can be decoded globally when a pair is available.
        self.cpr_cache = {}
        self.cpr_pair_decodes = 0
        self.pending_cpr_message_ids = set()

    def mark_message(self, message, error=False, reason=""):
        """Mark a message in Supabase, or report its local status in backup mode."""
        message_id = message.get("id", "?")
        if self.backup_mode:
            status = "ERROR" if error else "PROCESSED"
            self.status_counts[status] += 1
            if reason:
                self.reason_counts[reason] += 1
            print(f"Message {message_id}: {status}" + (f" - {reason}" if reason else ""))
            return

        try:
            supabase.table("raw_msg").update({
                "used": True,
                "error": error
            }).eq("id", message_id).execute()

            status = "ERROR" if error else "PROCESSED"
            print(f"Message {message_id}: {status}" + (f" - {reason}" if reason else ""))
        except Exception as exc:
            print(f"Failed to update message {message_id}: {exc}")
            raise

    def _store_position(self, icao, callsign, lat, lon, altitude, timestamp):
        row = {
            "icao": icao,
            "callsign": callsign,
            "lat": float(lat),
            "lon": float(lon),
            "altitude": altitude,
            "timestamp": int(timestamp),
            "pred": False,
        }
        if self.backup_mode:
            self.local_positions.append(row)
        else:
            supabase.table("position_data").insert(row).execute()

    def _store_velocity(self, icao, callsign, speed, heading, vertical_rate, speed_type, timestamp):
        row = {
            "icao": icao,
            "callsign": callsign,
            "speed": speed,
            "heading": heading,
            "vertical_rate": vertical_rate,
            "speed_type": speed_type,
            "timestamp": int(timestamp),
            "pred": False,
        }
        if self.backup_mode:
            self.local_velocities.append(row)
        else:
            supabase.table("velocity_data").insert(row).execute()

    @staticmethod
    def _position_type_family(typecode):
        """Return the CPR family for a position type code."""
        if 5 <= typecode <= 8:
            return "surface"
        if 9 <= typecode <= 18:
            return "airborne_baro"
        if 20 <= typecode <= 22:
            return "airborne_gnss"
        return None

    def _decode_backup_position(self, msg, icao, typecode, timestamp, message_id):
        """Try global even/odd CPR first, returning coordinates and paired ID.

        pyModeS global CPR decoding uses the even and odd frames together. If a
        suitable pair is unavailable, the caller can fall back to position_with_ref.
        """
        # CPR format flag is bit 54 of the 112-bit Mode-S message (0=even, 1=odd).
        odd_flag = (int(msg, 16) >> 58) & 1
        parity = "odd" if odd_flag else "even"
        frame = {
            "msg": msg,
            "timestamp": int(timestamp),
            "id": message_id,
            "typecode": typecode,
            "family": self._position_type_family(typecode),
        }

        aircraft_frames = self.cpr_cache.setdefault(icao, {})
        aircraft_frames[parity] = frame
        even = aircraft_frames.get("even")
        odd = aircraft_frames.get("odd")

        if not even or not odd or even["id"] == odd["id"]:
            return None, None, int(timestamp), None

        if not even["family"] or even["family"] != odd["family"]:
            return None, None, int(timestamp), None

        max_pair_age = 25 if even["family"] == "surface" else 10
        if abs(even["timestamp"] - odd["timestamp"]) > max_pair_age:
            return None, None, int(timestamp), None

        try:
            lat, lon = pms.adsb.position(
                even["msg"],
                odd["msg"],
                even["timestamp"],
                odd["timestamp"],
                det_coords[0],
                det_coords[1],
            )
        except Exception:
            # A mismatched or otherwise unusable pair should not prevent trying
            # the single-message reference decoder in the caller.
            return None, None, int(timestamp), None

        if lat is None or lon is None:
            return None, None, int(timestamp), None

        paired_frame = odd if message_id == even["id"] else even
        self.cpr_pair_decodes += 1
        pair_timestamp = max(even["timestamp"], odd["timestamp"])
        return lat, lon, pair_timestamp, paired_frame["id"]

    def flush_buffer(self, icao):
        """Process buffered messages once a callsign is available."""
        if icao not in self.buffers:
            return

        callsign = self.callsigns.get(icao)
        if not callsign:
            return

        # Keep entries until they have been successfully processed.
        pending = self.buffers[icao]

        while pending:
            entry = pending[0]

            if entry["type"] == "position":
                self._store_position(
                    icao, callsign, entry["lat"], entry["lon"],
                    entry["altitude"], entry["timestamp"]
                )

            elif entry["type"] == "velocity":
                self._store_velocity(
                    icao, callsign, entry["speed"], entry["heading"],
                    entry["vertical_rate"], entry["speed_type"], entry["timestamp"]
                )

            # Mark used only after the data insert succeeds in database mode.
            self.mark_message(
                {"id": entry["msg_id"]},
                error=False,
                reason="Buffered message processed"
            )

            paired_msg_id = entry.get("paired_msg_id")
            if paired_msg_id is not None:
                self.mark_message(
                    {"id": paired_msg_id},
                    error=False,
                    reason="Paired CPR message processed"
                )

            pending.pop(0)

        del self.buffers[icao]

    def handle_messages(self, messages):
        for message in messages:
            if message.get("used", False):
                continue

            msg = message.get("msg", "")

            # --- VALIDATE MESSAGE LENGTH ---
            if not isinstance(msg, str) or len(msg) != 28:
                self.mark_message(message, error=True, reason="Invalid message length")
                continue

            # --- VALIDATE DOWNLINK FORMAT AND CRC ---
            try:
                df = pms.df(msg)

                if df != 17:
                    self.mark_message(message, error=True, reason="Not an ADS-B message (DF != 17)")
                    continue

                if pms.crc(msg) != 0:
                    self.mark_message(message, error=True, reason="CRC validation failed")
                    continue

            except Exception as exc:
                self.mark_message(message, error=True, reason=f"Message validation exception: {exc}")
                continue

            # --- EXTRACT AIRCRAFT INFORMATION ---
            try:
                raw_timestamp = message.get("timestamp")
                if raw_timestamp is None:
                    self.mark_message(message, error=True, reason="Missing message timestamp")
                    continue
                try:
                    timestamp = int(raw_timestamp)
                except (TypeError, ValueError):
                    self.mark_message(message, error=True, reason="Invalid message timestamp")
                    continue

                icao = normalize_icao(pms.adsb.icao(msg))
                if not icao:
                    self.mark_message(message, error=True, reason="Could not decode ICAO address")
                    continue
                tc = pms.adsb.typecode(msg)

                # --- CALLSIGN: TYPE CODES 1-4 ---
                if 1 <= tc <= 4:
                    callsign_value = pms.adsb.callsign(msg)
                    callsign = callsign_value.strip() if callsign_value else ""

                    if not callsign:
                        self.mark_message(message, error=True, reason="Empty callsign")
                        continue

                    self.callsigns[icao] = callsign
                    print(f"Callsign updated: {icao} -> {callsign}")
                    self.flush_buffer(icao)
                    self.mark_message(message, error=False, reason="Callsign processed")
                    continue

                callsign = self.callsigns.get(icao)

                # --- POSITION: TYPE CODES 5-18 AND 20-22 ---
                if 5 <= tc <= 18 or 20 <= tc <= 22:
                    paired_msg_id = None
                    position_timestamp = timestamp
                    decoded_by_pair = False

                    # The backup decoder should not depend solely on the fixed
                    # receiver reference. Prefer global CPR when an opposite-parity
                    # frame for this aircraft is available.
                    if self.backup_mode:
                        lat, lon, position_timestamp, paired_msg_id = self._decode_backup_position(
                            msg, icao, tc, timestamp, message.get("id")
                        )
                        decoded_by_pair = lat is not None and lon is not None
                    else:
                        lat, lon = None, None

                    # Fallback for sparse backups (or the existing database mode):
                    # a single CPR frame can be decoded if the reference is nearby.
                    if lat is None or lon is None:
                        try:
                            lat, lon = pms.adsb.position_with_ref(
                                msg, det_coords[0], det_coords[1]
                            )
                        except Exception:
                            lat, lon = None, None
                        position_timestamp = timestamp
                        paired_msg_id = None

                    if lat is None or lon is None:
                        if self.backup_mode:
                            # Keep this frame available for a later even/odd pair.
                            # Do not count it as bad yet: its coordinates may be
                            # recoverable when the matching CPR frame is encountered.
                            self.pending_cpr_message_ids.add(message.get("id"))
                            print(
                                f"Message {message.get('id', '?')}: waiting for a matching CPR frame; "
                                "single-message position decoding failed"
                            )
                        else:
                            self.mark_message(message, error=True, reason="Could not decode position")
                        continue

                    altitude = pms.adsb.altitude(msg) if (9 <= tc <= 18 or 20 <= tc <= 22) else None
                    paired_was_pending = (
                        self.backup_mode and paired_msg_id in self.pending_cpr_message_ids
                    )
                    if paired_was_pending:
                        self.pending_cpr_message_ids.discard(paired_msg_id)

                    if callsign:
                        self._store_position(
                            icao, callsign, lat, lon, altitude, position_timestamp
                        )
                        self.mark_message(
                            message,
                            error=False,
                            reason="Position decoded with global CPR" if decoded_by_pair else "Position processed",
                        )
                        if paired_was_pending:
                            self.mark_message(
                                {"id": paired_msg_id},
                                error=False,
                                reason="Paired CPR message processed",
                            )
                    else:
                        # No callsign yet: hold the decoded record until one appears.
                        # Only attach the paired ID if that frame was also waiting
                        # for CPR decoding; already-decoded frames need no second mark.
                        buffer_entry = {
                            "msg_id": message.get("id"),
                            "type": "position",
                            "lat": lat,
                            "lon": lon,
                            "altitude": altitude,
                            "timestamp": position_timestamp,
                        }
                        if paired_was_pending:
                            buffer_entry["paired_msg_id"] = paired_msg_id
                        self.buffers.setdefault(icao, []).append(buffer_entry)

                # --- VELOCITY: TYPE CODE 19 ---
                elif tc == 19:
                    velocity = pms.adsb.velocity(msg)

                    speed = int(velocity[0]) if velocity[0] is not None else None
                    heading = int(velocity[1]) if velocity[1] is not None else None
                    vertical_rate = int(velocity[2]) if velocity[2] is not None else None

                    if heading is None:
                        self.mark_message(message, error=True, reason="Velocity message has no heading")
                        continue

                    if callsign:
                        self._store_velocity(
                            icao, callsign, speed, heading, vertical_rate, velocity[3], timestamp
                        )
                        self.mark_message(message, error=False, reason="Velocity processed")
                    else:
                        self.buffers.setdefault(icao, []).append({
                            "msg_id": message.get("id"),
                            "type": "velocity",
                            "speed": speed,
                            "heading": heading,
                            "vertical_rate": vertical_rate,
                            "speed_type": velocity[3],
                            "timestamp": timestamp,
                        })

                # --- UNSUPPORTED TYPE CODE ---
                else:
                    self.mark_message(message, error=True, reason=f"Unsupported type code: {tc}")

            except Exception as exc:
                # Database/API errors are intentionally not marked as message errors.
                # In backup mode, this also keeps an individual parsing issue from stopping the run.
                print(f"Error processing message {message.get('id', '?')}: {exc}")


def print_timestamp_coverage(label, timestamps):
    """Print UTC date coverage and point/message counts for troubleshooting."""
    valid_timestamps = []
    for value in timestamps:
        number = _number(value)
        if number is not None:
            valid_timestamps.append(int(number))

    print(f"\n{label}:")
    if not valid_timestamps:
        print("  No timestamps available.")
        return

    first = datetime.fromtimestamp(min(valid_timestamps), tz=timezone.utc)
    last = datetime.fromtimestamp(max(valid_timestamps), tz=timezone.utc)
    print(f"  Earliest: {first.isoformat()}")
    print(f"  Latest:   {last.isoformat()}")

    per_day = Counter(
        datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        for ts in valid_timestamps
    )
    print("  Records per UTC day:")
    for day, count in sorted(per_day.items()):
        print(f"    {day}: {count:,}")


def load_backup_messages(path):
    """Load valid Message,Timestamp records, skipping corrupted CSV lines.

    The backup format is intentionally simple: one unquoted ADS-B message and
    one integer timestamp per physical line. A valid message must be exactly
    28 hexadecimal characters. Timestamps with 13 digits are interpreted as
    Unix milliseconds; 10-digit timestamps are treated as Unix seconds.

    The source file is never modified. Malformed lines are ignored and reported.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Backup input CSV not found: {path}")

    messages = []
    invalid_count = 0
    invalid_examples = []
    line_count = 0
    header_found = False
    message_index = None
    timestamp_index = None

    # Read physical lines rather than using pandas' CSV parser. That way a
    # damaged line with extra commas/quotes does not stop the entire backup.
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as csv_file:
        for line_number, raw_line in enumerate(csv_file, start=1):
            line_count += 1
            line = raw_line.strip()
            if not line:
                continue

            fields = [field.strip() for field in line.split(",")]

            if not header_found:
                normalized_header = [field.lower() for field in fields]
                if len(normalized_header) != 2 or "message" not in normalized_header or "timestamp" not in normalized_header:
                    raise ValueError(
                        f"Backup CSV {path} must start with a two-column 'Message,Timestamp' header; "
                        f"found {fields!r} on line {line_number}."
                    )
                message_index = normalized_header.index("message")
                timestamp_index = normalized_header.index("timestamp")
                header_found = True
                continue

            reason = None
            if len(fields) != 2:
                reason = f"expected 2 comma-separated fields, found {len(fields)}"
            else:
                raw_message = fields[message_index].upper()
                raw_timestamp = fields[timestamp_index]

                if re.fullmatch(r"[0-9A-F]{28}", raw_message) is None:
                    reason = "message is not exactly 28 hexadecimal characters"
                elif re.fullmatch(r"[0-9]+", raw_timestamp) is None:
                    reason = "timestamp is not a non-negative integer"
                else:
                    try:
                        timestamp_value = int(raw_timestamp)
                        timestamp = (
                            timestamp_value // 1000
                            if timestamp_value >= 100_000_000_000
                            else timestamp_value
                        )
                    except (TypeError, ValueError, OverflowError):
                        reason = "timestamp could not be parsed"

            if reason is not None:
                invalid_count += 1
                if len(invalid_examples) < 10:
                    invalid_examples.append((line_number, reason, line[:120]))
                continue

            messages.append({
                # Use the source line number for helpful diagnostics.
                "id": line_number,
                "msg": raw_message,
                "timestamp": timestamp,
                "used": False,
            })

    if not header_found:
        raise ValueError(f"Backup CSV {path} is empty or has no Message,Timestamp header.")

    # Stable chronological ordering lets the callsign cache see earlier
    # identification messages before processing later positions.
    messages.sort(key=lambda item: (item["timestamp"], item["id"]))

    print(
        f"Read {line_count:,} physical line(s) from {path}; "
        f"loaded {len(messages):,} valid ADS-B message(s)."
    )
    if invalid_count:
        print(f"Skipped {invalid_count:,} malformed/corrupted data line(s).")
        for bad_line_number, reason, example in invalid_examples:
            print(f"  Line {bad_line_number}: {reason}: {example!r}")
        if invalid_count > len(invalid_examples):
            print(f"  ... plus {invalid_count - len(invalid_examples):,} additional malformed line(s).")

    print_timestamp_coverage(
        "Backup input timestamp coverage (UTC)",
        [message["timestamp"] for message in messages],
    )
    return messages


def build_local_trajectory_rows(positions, velocity_index):
    """Group positions and add nearest same-flight speed/heading for the export."""
    grouped = defaultdict(list)
    for point in positions:
        icao = normalize_icao(point.get("icao"))
        callsign = str(point.get("callsign") or "").strip()
        if not icao or not callsign:
            continue

        lat = _number(point.get("lat"))
        lon = _number(point.get("lon"))
        timestamp = _number(point.get("timestamp"))
        if lat is None or lon is None or timestamp is None:
            continue

        velocity = find_nearest_velocity(
            velocity_index, icao, callsign, int(timestamp)
        )
        grouped[(icao, callsign)].append({
            "lat": lat,
            "lon": lon,
            "altitude": point.get("altitude"),
            "timestamp": int(timestamp),
            "pred": bool(point.get("pred", False)),
            "speed": velocity["speed"] if velocity else None,
            "heading": velocity["heading"] if velocity else None,
        })

    trajectory_rows = []
    for row_id, ((icao, callsign), points) in enumerate(sorted(grouped.items()), start=1):
        points.sort(key=lambda point: point["timestamp"])
        trajectory_rows.append({
            "id": row_id,
            "icao": icao,
            "callsign": callsign,
            "trajectory": points,
        })

    return trajectory_rows


def add_predictions_to_local_trajectories(
    trajectory_rows, velocity_index, predicted_velocity_timestamps, model, scaler
):
    """Append forecast position/velocity values to local trajectory JSON points."""
    added_trajectories = 0
    skipped_trajectories = 0

    for row in trajectory_rows:
        points = row["trajectory"]
        real_points = sorted(
            (point for point in points if not _is_predicted_point(point)),
            key=lambda point: point["timestamp"],
        )
        existing_predicted = [point for point in points if _is_predicted_point(point)]
        icao = row["icao"]
        callsign = row["callsign"]
        key = (normalize_icao(icao), normalize_callsign(callsign))
        last_real = real_points[-1] if real_points else None
        last_velocity = (
            find_nearest_velocity(
                velocity_index, icao, callsign, last_real["timestamp"]
            ) if last_real else None
        )
        forecast = _make_prediction_points(
            icao,
            callsign,
            real_points,
            existing_predicted,
            predicted_velocity_timestamps.get(key, set()),
            last_velocity,
            model,
            scaler,
        )
        if forecast is None:
            skipped_trajectories += 1
            continue

        predicted_positions, predicted_velocities = forecast
        velocity_by_timestamp = {
            row["timestamp"]: row for row in predicted_velocities
        }
        for point in predicted_positions:
            velocity = velocity_by_timestamp.get(point["timestamp"])
            points.append({
                "lat": point["lat"],
                "lon": point["lon"],
                "altitude": point.get("altitude"),
                "timestamp": point["timestamp"],
                "pred": True,
                "speed": velocity["speed"] if velocity else None,
                "heading": velocity["heading"] if velocity else None,
            })
        added_trajectories += 1

    print(
        f"Local prediction pass finished: added predictions to {added_trajectories} "
        f"trajectory/trajectories; skipped {skipped_trajectories}."
    )


def write_local_trajectories_csv(trajectory_rows, output_path):
    """Write only complete trajectory points using the visualizer CSV schema."""
    # Final safety net: predictions may have introduced incomplete points too.
    filter_incomplete_local_trajectories(trajectory_rows, stage="final CSV export")

    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["id", "icao", "callsign", "trajectory"],
        )
        writer.writeheader()
        for row in trajectory_rows:
            writer.writerow({
                "id": row["id"],
                "icao": row["icao"],
                "callsign": row["callsign"],
                "trajectory": json.dumps(
                    row["trajectory"], separators=(",", ":"), ensure_ascii=False
                ),
            })

    print(f"Wrote {len(trajectory_rows):,} trajectory row(s) to {output_path}.")


def run_backup_mode(input_path=DEFAULT_BACKUP_INPUT, output_path=DEFAULT_BACKUP_OUTPUT, no_drop_null=False):
    """Decode an ADS-B backup CSV entirely locally, without connecting to Supabase."""
    print("Running in local backup mode; Supabase will not be accessed.")
    messages = load_backup_messages(input_path)

    client = ADSBClient(backup_mode=True)
    client.handle_messages(messages)

    unassigned = sum(len(entries) for entries in client.buffers.values())
    if unassigned:
        print(
            f"Warning: {unassigned} decoded message(s) could not be assigned to a callsign "
            "because no callsign message was found for that ICAO."
        )

    print(
        f"Decoding finished: {len(client.local_positions):,} position(s), "
        f"{len(client.local_velocities):,} velocity message(s) decoded."
    )
    print(
        "Message handling summary: "
        f"{client.status_counts.get('PROCESSED', 0):,} processed/accepted, "
        f"{client.status_counts.get('ERROR', 0):,} rejected."
    )
    print(f"Global even/odd CPR position pairs decoded: {client.cpr_pair_decodes:,}.")
    if client.pending_cpr_message_ids:
        print(
            f"Warning: {len(client.pending_cpr_message_ids):,} position message(s) could not be "
            "decoded individually and had no usable opposite-parity CPR frame in the backup."
        )
    if client.reason_counts:
        print("Message outcomes by reason:")
        for reason, count in client.reason_counts.most_common():
            print(f"  {reason}: {count:,}")

    print_timestamp_coverage(
        "Decoded position timestamp coverage (UTC)",
        [point["timestamp"] for point in client.local_positions],
    )

    velocity_index, predicted_velocity_timestamps = build_velocity_index(client.local_velocities)
    trajectories = build_local_trajectory_rows(client.local_positions, velocity_index)

    # Match the SQL chores behavior before forecasting: incomplete real points
    # must not be used as the latest position or as model inputs.
    if (not no_drop_null):
        filter_incomplete_local_trajectories(trajectories, stage="before prediction")
        if not trajectories:
            print("No complete trajectories were decoded; writing an empty CSV with the required header.")

    # Predictions are local as well. The decoder and output still work if training
    # data is not available; in that case the CSV contains only real points.
    try:
        prediction_model, prediction_scaler = train_prediction_model()
        add_predictions_to_local_trajectories(
            trajectories, velocity_index, predicted_velocity_timestamps,
            prediction_model, prediction_scaler,
        )
    except Exception as exc:
        print(f"WARNING: trajectory prediction is disabled for this run: {exc}")

    write_local_trajectories_csv(trajectories, output_path)


def run_database_mode():
    """Run the original continuous Supabase-backed decoder."""
    global supabase

    load_dotenv()
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_KEY")
    if not url or not key:
        raise RuntimeError("SUPABASE_URL and SUPABASE_KEY must be set in the environment or .env file")
    supabase = create_client(url, key)

    # Load and train once, outside the while loop. If the training CSVs are absent,
    # ADS-B decoding continues, but trajectory prediction is disabled until fixed.
    prediction_model = None
    prediction_scaler = None
    try:
        prediction_model, prediction_scaler = train_prediction_model()
    except Exception as exc:
        print(f"WARNING: trajectory prediction is disabled: {exc}")

    client = ADSBClient()
    last_db_chore_timestamp = 0

    while True:
        # Perform database chores every 5 minutes.
        if time.time() - last_db_chore_timestamp >= 300:
            print("Performing database chores...")
            try:
                # 1. Rebuild trajectories from the currently stored positions.
                supabase.rpc("run_database_chores").execute()
                print("Initial database chores completed successfully.")

                # 2. Predict beyond each trajectory's latest real position and
                # persist those points with pred=True.
                if prediction_model is not None and prediction_scaler is not None:
                    predict_and_store_trajectories(prediction_model, prediction_scaler)
                else:
                    print("Skipping trajectory prediction because the model is unavailable.")

            except Exception as exc:
                print(f"Error during trajectory prediction cycle: {exc}")

            finally:
                # 3. Rebuild trajectories again so the table includes newly inserted
                # predicted positions. Run even if prediction raised an exception.
                try:
                    supabase.rpc("run_database_chores").execute()
                    print("Final database chores completed successfully.")
                    enrich_database_trajectories_with_velocity()
                except Exception as exc:
                    print(f"Error running final database chores: {exc}")

                last_db_chore_timestamp = time.time()

        print("Fetching raw messages...")
        messages = fetch_all_rows("raw_msg")
        client.handle_messages(messages)
        time.sleep(60)


def parse_args():
    parser = argparse.ArgumentParser(description="Decode ADS-B messages and build trajectories.")
    parser.add_argument(
        "--backup",
        action="store_true",
        help="Decode adsb_backup.csv locally and write trajectory_backup.csv without using Supabase.",
    )
    parser.add_argument(
        "--no_drop_null",
        action="store_true",
        help="Do not drop rows with null values in the trajectory CSV (default: False). Used with --backup.",
    )
    parser.add_argument(
        "--backup-file",
        default=DEFAULT_BACKUP_INPUT,
        help=f"Input backup CSV (default: {DEFAULT_BACKUP_INPUT}). Used with --backup.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_BACKUP_OUTPUT,
        help=f"Output trajectory CSV (default: {DEFAULT_BACKUP_OUTPUT}). Used with --backup.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.backup:
        run_backup_mode(args.backup_file, args.output, no_drop_null=args.no_drop_null)
    else:
        run_database_mode()


# Set this to the receiver/reference location used by the existing decoder.
det_coords = [-23.64699287757069, -46.57313694232773]
supabase: Client


if __name__ == "__main__":
    main()
