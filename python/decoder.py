import argparse
import csv
import glob
import json
import math
import os
import re
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyModeS as pms
from dotenv import load_dotenv
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from supabase import create_client, Client


# The notebook trains a one-step model. The decoder rolls it forward to
# preserve the existing forecast horizon.
N_PREDICTED_STEPS = 10
STEP_SECONDS = 10
RIDGE_ALPHA = 100_000.0  # BEST_ALPHA from the notebook's validation run
MAX_GROUND_SPEED_MPS = 420.0
MAX_ABS_VERTICAL_RATE_MPS = 100.0
MAX_POSITION_AGE_SECONDS = 20.0
MAX_HISTORY_INTERPOLATION_GAP_SECONDS = 2 * STEP_SECONDS
RIDGE_STATE_COLUMNS = ("lat", "lon", "velocity", "heading", "baroaltitude", "vertrate")

# A position only receives velocity metadata when a same-flight velocity sample
# is within this many seconds. Increase this after testing if needed.
MAX_VELOCITY_TIME_DIFF_SECONDS = 60
KNOTS_PER_METER_PER_SECOND = 1.9438444924406
METERS_PER_FOOT = 0.3048
MPS_PER_FOOT_PER_MINUTE = METERS_PER_FOOT / 60.0
EARTH_RADIUS_METERS = 6_371_008.8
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


def fetch_all_table_rows(table_name):
    """Fetch every row from a table, with pagination (without filtering by used)."""
    all_data = []
    page_size = 1000
    start = 0

    while True:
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
    """Load the notebook's OpenSky fields in metres, m/s and degrees."""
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
        "velocity": ("velocity",),
        "heading": ("heading",),
        "baroaltitude": ("baroaltitude",),
        "vertrate": ("vertrate",),
    }
    selected = {}
    for target, options in aliases.items():
        source = next((name for name in options if name in columns), None)
        if source is None:
            print(f"Skipping training CSV {path}: missing required {target} column")
            return None
        selected[source] = target

    for name in ("onground", "lastposupdate"):
        if name in columns:
            selected[name] = name
    identifiers = {
        source: "string" for source, target in selected.items()
        if target in ("icao24", "callsign")
    }
    try:
        frame = pd.read_csv(path, usecols=list(selected), dtype=identifiers)
    except Exception as exc:
        print(f"Skipping training CSV {path}: could not read data ({exc})")
        return None

    return frame.rename(columns=selected)


def _prepare_training_rows(frame):
    """Apply the notebook's airborne, freshness and plausibility filters."""
    frame["icao24"] = frame["icao24"].str.strip().str.upper()
    frame["callsign"] = frame["callsign"].fillna("").str.strip().str.upper()
    for col in ("time", *RIDGE_STATE_COLUMNS):
        numeric = pd.to_numeric(frame[col], errors="coerce")
        if col == "time" and numeric.isna().any():
            # Preserve support for older CSVs that use ISO timestamps.
            parsed = pd.to_datetime(frame.loc[numeric.isna(), col], utc=True, errors="coerce")
            numeric = numeric.fillna((parsed - pd.Timestamp(0, tz="UTC")).dt.total_seconds())
        frame[col] = numeric

    valid = (
        frame["icao24"].fillna("").ne("")
        & frame["time"].between(1_000_000_000, 4_000_000_000)
        & frame["lat"].between(-89.9, 89.9)
        & frame["lon"].between(-180, 180)
        & frame["velocity"].between(0, MAX_GROUND_SPEED_MPS)
        & frame["heading"].between(0, 360)
        & frame["vertrate"].abs().le(MAX_ABS_VERTICAL_RATE_MPS)
        & frame["baroaltitude"].between(-500, 25_000)
    )
    if "onground" in frame:
        onground = frame["onground"].astype("string").str.strip().str.lower()
        valid &= ~onground.isin(["true", "1", "t", "yes"])
    if "lastposupdate" in frame:
        age = frame["time"] - pd.to_numeric(frame["lastposupdate"], errors="coerce")
        valid &= age.between(0, MAX_POSITION_AGE_SECONDS)
        frame["position_age_s"] = age
    else:
        frame["position_age_s"] = 0.0

    keys = ["icao24", "callsign", "time"]
    return frame.loc[valid].sort_values(keys, kind="stable").drop_duplicates(keys, keep="last")


def _notebook_fit_rows(frame):
    """Keep the notebook's train and validation aircraft for its final fit."""
    aircraft = frame["icao24"].drop_duplicates().to_numpy()
    if len(aircraft) < 30:
        # The saved alpha also permits fitting smaller deployment datasets.
        return frame

    # Match the notebook's test and calibration holdouts.
    for fraction, seed in ((0.15, 42), (0.10 / 0.85, 43)):
        split = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
        keep, _ = next(split.split(aircraft, groups=aircraft))
        aircraft = aircraft[keep]

    # Preserve the notebook's train-then-validation order for scaling and fitting.
    split = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.75, random_state=44)
    train, validation = next(split.split(aircraft, groups=aircraft))
    return pd.concat((
        frame.loc[frame["icao24"].isin(aircraft[train])],
        frame.loc[frame["icao24"].isin(aircraft[validation])],
    ))


def _wrap_degrees(angle):
    return (angle + 180.0) % 360.0 - 180.0


def _local_displacement_m(previous, current):
    north = EARTH_RADIUS_METERS * np.deg2rad(current["lat"] - previous["lat"])
    east = (
        EARTH_RADIUS_METERS * np.cos(np.deg2rad(previous["lat"]))
        * np.deg2rad(_wrap_degrees(current["lon"] - previous["lon"]))
    )
    return north, east


def _ridge_features(previous, current, position_age_s):
    """Build the 22 features in the notebook's order for training and inference."""
    north, east = _local_displacement_m(previous, current)
    observed_north, observed_east = north / STEP_SECONDS, east / STEP_SECONDS
    speed, previous_speed = current["velocity"], previous["velocity"]
    heading = np.deg2rad(current["heading"])
    previous_heading = np.deg2rad(previous["heading"])
    sin_heading, cos_heading = np.sin(heading), np.cos(heading)
    velocity_north, velocity_east = speed * cos_heading, speed * sin_heading
    previous_north = previous_speed * np.cos(previous_heading)
    previous_east = previous_speed * np.sin(previous_heading)
    vertical_rate, previous_vertical_rate = current["vertrate"], previous["vertrate"]

    return np.column_stack((
        speed, previous_speed, (speed - previous_speed) / STEP_SECONDS,
        sin_heading, cos_heading,
        _wrap_degrees(current["heading"] - previous["heading"]) / STEP_SECONDS,
        observed_north, observed_east, velocity_north, velocity_east,
        observed_north - velocity_north, observed_east - velocity_east,
        (velocity_north - previous_north) / STEP_SECONDS,
        (velocity_east - previous_east) / STEP_SECONDS,
        current["baroaltitude"], vertical_rate, previous_vertical_rate,
        (vertical_rate - previous_vertical_rate) / STEP_SECONDS,
        (current["baroaltitude"] - previous["baroaltitude"]) / STEP_SECONDS,
        current["lat"], np.cos(np.deg2rad(current["lat"])), position_age_s,
    ))


def _make_training_xy(frame):
    """Build residual targets and features from contiguous 10-second triplets."""
    time_values = frame["time"].to_numpy(dtype=float)
    aircraft = frame["icao24"].to_numpy()
    callsigns = frame["callsign"].to_numpy()
    adjacent = (
        (aircraft[:-1] == aircraft[1:])
        & (callsigns[:-1] == callsigns[1:])
        & np.isclose(np.diff(time_values), STEP_SECONDS, rtol=0, atol=1e-6)
    )
    center = np.flatnonzero(adjacent[:-1] & adjacent[1:]) + 1
    states = {col: frame[col].to_numpy(dtype=float) for col in RIDGE_STATE_COLUMNS}
    previous = {col: values[center - 1] for col, values in states.items()}
    current = {col: values[center] for col, values in states.items()}
    following = {col: values[center + 1] for col, values in states.items()}
    max_distance = MAX_GROUND_SPEED_MPS * STEP_SECONDS
    north_next, east_next = _local_displacement_m(current, following)
    valid = (
        (np.hypot(*_local_displacement_m(previous, current)) <= max_distance)
        & (np.hypot(north_next, east_next) <= max_distance)
    )
    if not valid.any():
        raise ValueError("No plausible 10-second training triplets (t-10, t, t+10) were found")

    previous = {col: values[valid] for col, values in previous.items()}
    current = {col: values[valid] for col, values in current.items()}
    following = {col: values[valid] for col, values in following.items()}
    age = frame["position_age_s"].to_numpy(dtype=float)[center[valid]]
    X = _ridge_features(previous, current, age)
    heading_rad = np.deg2rad(current["heading"])
    north_baseline = current["velocity"] * np.cos(heading_rad) * STEP_SECONDS
    east_baseline = current["velocity"] * np.sin(heading_rad) * STEP_SECONDS
    altitude_baseline = current["baroaltitude"] + current["vertrate"] * STEP_SECONDS
    y = np.column_stack((
        north_next[valid] - north_baseline,
        east_next[valid] - east_baseline,
        following["velocity"] - current["velocity"],
        following["baroaltitude"] - altitude_baseline,
        _wrap_degrees(following["heading"] - current["heading"]),
    ))
    return X, y


@dataclass(frozen=True)
class RidgeTrajectoryModel:
    model: Ridge
    input_scaler: StandardScaler
    target_scaler: StandardScaler

    def predict_next(self, previous, current):
        # A decoded position is timestamped at receipt, so its age at t is zero.
        features = _ridge_features(previous, current, position_age_s=0.0)
        scaled = self.model.predict(self.input_scaler.transform(features))
        dn, de, dv, da, dh = self.target_scaler.inverse_transform(scaled)[0]

        latitude = math.radians(current["lat"])
        heading = math.radians(current["heading"])
        distance = current["velocity"] * STEP_SECONDS
        north = distance * math.cos(heading) + dn
        east = distance * math.sin(heading) + de
        altitude = current["baroaltitude"] + current["vertrate"] * STEP_SECONDS + da
        return {
            "lat": current["lat"] + math.degrees(north / EARTH_RADIUS_METERS),
            "lon": _wrap_degrees(
                current["lon"] + math.degrees(east / (EARTH_RADIUS_METERS * math.cos(latitude)))
            ),
            "velocity": float(np.clip(current["velocity"] + dv, 0, MAX_GROUND_SPEED_MPS)),
            "heading": (current["heading"] + dh) % 360.0,
            "baroaltitude": altitude,
            "vertrate": float(np.clip(
                (altitude - current["baroaltitude"]) / STEP_SECONDS,
                -MAX_ABS_VERTICAL_RATE_MPS, MAX_ABS_VERTICAL_RATE_MPS,
            )),
        }


def train_prediction_model():
    """Fit the notebook's scaled residual Ridge once for either decoder mode."""
    csv_paths = sorted(glob.glob("data/*.csv"))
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
            "Ridge needs OpenSky CSVs with time, icao24, callsign, lat, lon, "
            "velocity, heading, baroaltitude and vertrate."
        )

    training = pd.concat(frames, ignore_index=True)
    del frames
    training = _notebook_fit_rows(_prepare_training_rows(training))
    X, y = _make_training_xy(training)
    del training
    input_scaler = StandardScaler(copy=False)
    target_scaler = StandardScaler(copy=False)
    model = Ridge(alpha=RIDGE_ALPHA, solver="auto", copy_X=False)
    model.fit(input_scaler.fit_transform(X), target_scaler.fit_transform(y))
    print(f"Ridge ready (alpha={RIDGE_ALPHA:g}, {len(X):,} training windows).")
    return RidgeTrajectoryModel(model, input_scaler, target_scaler)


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
    """Index ground velocity by flight, forecast flag and timestamp."""
    grouped = defaultdict(dict)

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
        if speed_type in {"AS", "IAS", "TAS", "AIRSPEED"}:
            continue

        timestamp = int(timestamp)
        key = (icao, callsign, _is_predicted_point(row))

        normalized = {
            "timestamp": timestamp,
            "speed": speed,
            "heading": heading % 360.0,
            "vertical_rate": _number(row.get("vertical_rate")),
        }

        current = grouped[key].get(timestamp)
        if current is None or (
            current["vertical_rate"] is None and normalized["vertical_rate"] is not None
        ):
            grouped[key][timestamp] = normalized

    index = {}
    for key, rows_by_timestamp in grouped.items():
        records = [rows_by_timestamp[ts] for ts in sorted(rows_by_timestamp)]
        timestamps = [record["timestamp"] for record in records]
        index[key] = (timestamps, records)

    return index


def find_nearest_velocity(velocity_index, icao, callsign, timestamp, *, pred=False, causal=False):
    """Find a same-flight velocity, optionally using only reports at or before t."""
    key = (normalize_icao(icao), normalize_callsign(callsign), pred)
    target_timestamp = _number(timestamp)
    if target_timestamp is None:
        return None

    bucket = velocity_index.get(key)
    if not bucket:
        return None

    timestamps, records = bucket
    target_timestamp = int(target_timestamp)
    index = bisect_right(timestamps, target_timestamp)
    candidates = records[max(0, index - 1):index]
    if not causal and index < len(records):
        candidates.append(records[index])
    if not candidates:
        return None

    best = min(candidates, key=lambda row: abs(row["timestamp"] - target_timestamp))
    if abs(best["timestamp"] - target_timestamp) > MAX_VELOCITY_TIME_DIFF_SECONDS:
        return None
    return best


def attach_velocity_to_points(points, icao, callsign, velocity_index):
    """Add the nearest speed/heading pair to each point, or None when too old."""
    for point in points:
        velocity = find_nearest_velocity(
            velocity_index, icao, callsign, point.get("timestamp"), pred=_is_predicted_point(point)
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


def predict_and_store_trajectories(model):
    """Forecast trajectories and persist matching predicted position/velocity rows."""
    trajectory_rows = fetch_all_table_rows("trajectory")
    velocity_rows = fetch_all_table_rows("velocity_data")
    velocity_index = build_velocity_index(velocity_rows)

    inserted_positions = 0
    inserted_velocities = 0
    skipped_count = 0

    for row in trajectory_rows:
        icao = normalize_icao(row.get("icao") or row.get("icao24"))
        callsign = str(row.get("callsign") or "").strip()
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
        forecast = _make_prediction_points(icao, callsign, real_points, velocity_index, model)
        velocity_key = (icao, normalize_callsign(callsign), True)
        _, stored_velocities = velocity_index.get(velocity_key, ([], []))
        if forecast is None or _forecast_matches(forecast, predicted_points, stored_velocities):
            skipped_count += 1
            continue

        predicted_position_rows, predicted_velocity_rows, method = forecast
        try:
            # Publishing positions last keeps new forecasts paired with their
            # velocities. A partial write is detected and retried on the next pass.
            supabase.table("position_data").delete().eq("icao", icao).eq(
                "callsign", callsign
            ).eq("pred", True).execute()
            supabase.table("velocity_data").delete().eq("icao", icao).eq(
                "callsign", callsign
            ).eq("pred", True).execute()

            supabase.table("velocity_data").insert(predicted_velocity_rows).execute()
            supabase.table("position_data").insert(predicted_position_rows).execute()

            inserted_positions += len(predicted_position_rows)
            inserted_velocities += len(predicted_velocity_rows)
            print(
                f"Stored {len(predicted_position_rows)} predicted position(s) and "
                f"{len(predicted_velocity_rows)} predicted velocity row(s) for "
                f"{icao}/{callsign} using {method} through timestamp "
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


def _forecast_matches(forecast, stored_positions, stored_velocities):
    """Check values as well as timestamps so older-model forecasts get replaced."""
    positions, velocities, _ = forecast
    if len(positions) != len(stored_positions) or len(velocities) != len(stored_velocities):
        return False

    by_time = {point["timestamp"]: point for point in stored_positions}
    for point in positions:
        stored = by_time.get(point["timestamp"])
        if stored is None or _number(stored.get("altitude")) != point["altitude"]:
            return False
        if not (
            math.isclose(stored["lat"], point["lat"], rel_tol=0, abs_tol=1e-6)
            and abs(_wrap_degrees(stored["lon"] - point["lon"])) <= 1e-6
        ):
            return False

    fields = ("timestamp", "speed", "heading", "vertical_rate")
    return {
        tuple(row[field] for field in fields) for row in velocities
    } == {
        tuple(row[field] for field in fields) for row in stored_velocities
    }


def enrich_database_trajectories_with_velocity():
    """Persist speed/heading in each trajectory JSON after the SQL rebuild."""
    trajectory_rows = fetch_all_table_rows("trajectory")
    velocity_rows = fetch_all_table_rows("velocity_data")
    velocity_index = build_velocity_index(velocity_rows)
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


def _position_at(points, timestamp):
    """Align irregular ADS-B positions to t-10 without extrapolating history."""
    for index in range(len(points) - 2, -1, -1):
        before = points[index]
        if before["timestamp"] <= timestamp:
            break
    else:
        return None

    if before["timestamp"] == timestamp:
        return before

    after = points[index + 1]
    gap = after["timestamp"] - before["timestamp"]
    alt_before = _number(before.get("altitude"))
    alt_after = _number(after.get("altitude"))
    if gap > MAX_HISTORY_INTERPOLATION_GAP_SECONDS or alt_before is None or alt_after is None:
        return None
    if np.hypot(*_local_displacement_m(before, after)) > MAX_GROUND_SPEED_MPS * gap:
        return None

    fraction = (timestamp - before["timestamp"]) / gap
    return {
        "lat": before["lat"] + fraction * (after["lat"] - before["lat"]),
        "lon": _wrap_degrees(
            before["lon"] + fraction * _wrap_degrees(after["lon"] - before["lon"])
        ),
        "altitude": alt_before + fraction * (alt_after - alt_before),
    }


def _observed_state(position, velocity):
    """Convert decoded feet, knots and feet/minute to the notebook's SI units."""
    if position is None or velocity is None:
        return None
    # The existing altitude field carries feet without an altitude-source flag.
    altitude_ft = _number(position.get("altitude"))
    lat, lon = position["lat"], position["lon"]
    if altitude_ft is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None

    vertical_rate_fpm = velocity["vertical_rate"]
    return {
        "lat": lat,
        "lon": lon,
        "velocity": velocity["speed"] / KNOTS_PER_METER_PER_SECOND,
        "heading": velocity["heading"],
        "baroaltitude": altitude_ft * METERS_PER_FOOT,
        "vertrate": (
            None if vertical_rate_fpm is None else vertical_rate_fpm * MPS_PER_FOOT_PER_MINUTE
        ),
    }


def _ridge_state(position, velocity):
    state = _observed_state(position, velocity)
    if state is None or state["vertrate"] is None:
        return None
    if (
        abs(state["lat"]) <= 89.9
        and -500 <= state["baroaltitude"] <= 25_000
        and 0 <= state["velocity"] <= MAX_GROUND_SPEED_MPS
        and abs(state["vertrate"]) <= MAX_ABS_VERTICAL_RATE_MPS
    ):
        return state
    return None


def _ridge_forecast_states(icao, callsign, real_points, velocity_index, model):
    """Roll out Ridge when the flight has the notebook's required input states."""
    if model is None or len(real_points) < 2:
        return None
    last = real_points[-1]
    start = last["timestamp"]
    previous_time = start - STEP_SECONDS
    previous = _ridge_state(
        _position_at(real_points, previous_time),
        find_nearest_velocity(velocity_index, icao, callsign, previous_time, causal=True),
    )
    current = _ridge_state(
        last,
        find_nearest_velocity(velocity_index, icao, callsign, start, causal=True),
    )
    if previous is None or current is None:
        return None
    if np.hypot(*_local_displacement_m(previous, current)) > MAX_GROUND_SPEED_MPS * STEP_SECONDS:
        return None

    states = [current]
    try:
        for _ in range(N_PREDICTED_STEPS):
            previous, current = current, model.predict_next(previous, current)
            if not np.isfinite(list(current.values())).all() or abs(current["lat"]) > 89.9:
                return None
            states.append(current)
    except (ValueError, ArithmeticError) as exc:
        print(f"Ridge prediction failed for {icao}/{callsign}: {exc}")
        return None
    return states


def _constant_velocity_states(origin):
    """Project ground speed and track at every step using a spherical Earth."""
    current = dict(origin)
    # Hold altitude if there is no reported vertical rate.
    if current["vertrate"] is None:
        current["vertrate"] = 0.0
    states = [current]
    angular_distance = current["velocity"] * STEP_SECONDS / EARTH_RADIUS_METERS
    sin_distance, cos_distance = math.sin(angular_distance), math.cos(angular_distance)
    bearing = math.radians(current["heading"])
    sin_bearing, cos_bearing = math.sin(bearing), math.cos(bearing)

    for _ in range(N_PREDICTED_STEPS):
        latitude = math.radians(current["lat"])
        sin_latitude, cos_latitude = math.sin(latitude), math.cos(latitude)
        sin_next_latitude = sin_latitude * cos_distance + cos_latitude * sin_distance * cos_bearing
        next_latitude = math.asin(max(-1.0, min(1.0, sin_next_latitude)))
        delta_longitude = math.atan2(
            sin_bearing * sin_distance * cos_latitude,
            cos_distance - sin_latitude * math.sin(next_latitude),
        )
        current = {
            **current,
            "lat": math.degrees(next_latitude),
            "lon": _wrap_degrees(current["lon"] + math.degrees(delta_longitude)),
            "baroaltitude": current["baroaltitude"] + current["vertrate"] * STEP_SECONDS,
        }
        states.append(current)
    return states


def _make_prediction_points(icao, callsign, real_points, velocity_index, model):
    """Return matching forecast rows and the method used, when inputs are available."""
    if not real_points:
        return None
    last = real_points[-1]
    start = last["timestamp"]

    states = _ridge_forecast_states(icao, callsign, real_points, velocity_index, model)
    method = "Ridge"
    if states is None:
        # Match velocity to the observed endpoint as we do for exported points.
        velocity = find_nearest_velocity(velocity_index, icao, callsign, start)
        origin = _observed_state(last, velocity)
        if origin is None:
            return None
        states = _constant_velocity_states(origin)
        method = "constant velocity"

    positions = []
    velocities = []
    for step, state in enumerate(states):
        # Include the observed endpoint as the start of the predicted polyline.
        common = {
            "icao": icao,
            "callsign": callsign,
            "timestamp": start + step * STEP_SECONDS,
            "pred": True,
        }
        positions.append({
            **common,
            "lat": state["lat"],
            "lon": state["lon"],
            "altitude": round(state["baroaltitude"] / METERS_PER_FOOT),
        })
        velocities.append({
            **common,
            "speed": round(state["velocity"] * KNOTS_PER_METER_PER_SECOND),
            "heading": round(state["heading"]) % 360,
            "vertical_rate": round(state["vertrate"] / MPS_PER_FOOT_PER_MINUTE),
            "speed_type": "GS",
        })
    return positions, velocities, method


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

        pred = _is_predicted_point(point)
        velocity = find_nearest_velocity(velocity_index, icao, callsign, int(timestamp), pred=pred)
        grouped[(icao, callsign)].append({
            "lat": lat,
            "lon": lon,
            "altitude": point.get("altitude"),
            "timestamp": int(timestamp),
            "pred": pred,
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


def add_predictions_to_local_trajectories(trajectory_rows, velocity_index, model):
    """Add the shared forecast to the visualizer's trajectory CSV data."""
    added_trajectories = Counter()
    skipped_trajectories = 0

    for row in trajectory_rows:
        points = row["trajectory"]
        real_points = sorted(
            (point for point in points if not _is_predicted_point(point)),
            key=lambda point: point["timestamp"],
        )
        icao = row["icao"]
        callsign = row["callsign"]
        forecast = _make_prediction_points(icao, callsign, real_points, velocity_index, model)
        if forecast is None:
            skipped_trajectories += 1
            continue

        predicted_positions, predicted_velocities, method = forecast
        points[:] = real_points
        for point, velocity in zip(predicted_positions, predicted_velocities):
            points.append({
                "lat": point["lat"],
                "lon": point["lon"],
                "altitude": point["altitude"],
                "timestamp": point["timestamp"],
                "pred": True,
                "speed": velocity["speed"],
                "heading": velocity["heading"],
            })
        added_trajectories[method] += 1

    print(
        f"Local prediction pass added {added_trajectories['Ridge']} Ridge and "
        f"{added_trajectories['constant velocity']} constant-velocity forecast(s). "
        f"Skipped {skipped_trajectories} trajectories without usable forecast inputs."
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

    velocity_index = build_velocity_index(client.local_velocities)
    trajectories = build_local_trajectory_rows(client.local_positions, velocity_index)

    # Match the SQL chores behavior before forecasting: incomplete real points
    # must not be used as the latest position or as model inputs.
    if (not no_drop_null):
        filter_incomplete_local_trajectories(trajectories, stage="before prediction")
        if not trajectories:
            print("No complete trajectories were decoded; writing an empty CSV with the required header.")

    # Both modes can forecast from decoded ground velocity if training is unavailable.
    prediction_model = None
    try:
        prediction_model = train_prediction_model()
    except Exception as exc:
        print(f"Ridge unavailable ({exc}). Using constant-velocity forecasts.")

    add_predictions_to_local_trajectories(trajectories, velocity_index, prediction_model)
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

    # Load and train once outside the loop, then fall back to ground velocity as needed.
    prediction_model = None
    try:
        prediction_model = train_prediction_model()
    except Exception as exc:
        print(f"Ridge unavailable ({exc}). Using constant-velocity forecasts.")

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
                predict_and_store_trajectories(prediction_model)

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
