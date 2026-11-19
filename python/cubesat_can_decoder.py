from __future__ import annotations

import argparse
import csv
import json
import math
import re
import struct
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path


def field(offset, length=1, kind="uint", scale=1, unit=None,
          confidence="inferred", byte_order="big", **extra):
    return dict(offset=offset, length=length, kind=kind, byte_order=byte_order,
                scale=scale, unit=unit, confidence=confidence, **extra)


def word_candidates(offset):
    return field(offset, 2, kind="unknown", confidence="unconfirmed",
                 candidates={
                     "signed_16_big_endian": field(offset, 2, "int"),
                     "signed_16_little_endian": field(
                         offset, 2, "int", byte_order="little"),
                 }, resolve_if_equal=True)


DEFAULT_CONFIG = {
    "config_version": 1,
    "layout_basis": "Inferred from can_backup.csv and the user-provided table; "
                    "not verified against transmitter firmware.",
    "message_types": {
        "5F8B4": {
            "name": "EPS_power",
            "notes": "Eight independent unsigned bytes. Voltage /10, current "
                     "/100, battery temperature unscaled. Subzero temperature "
                     "encoding and current overflow behavior are unconfirmed.",
            "fields": {
                "STATUS": field(0, confidence="byte_value"),
                "VOUT_1": field(1, scale=0.1, unit="V"),
                "CURRENT_1": field(2, scale=0.01, unit="A"),
                "VOUT_2": field(3, scale=0.1, unit="V"),
                "CURRENT_2": field(4, scale=0.01, unit="A"),
                "BAT_VOUT": field(5, scale=0.1, unit="V"),
                "CURRENT_SOLAR": field(6, scale=0.01, unit="A"),
                "TEMP_BAT": field(7, unit="degC", expected_range=[-40, 125]),
            },
        },
        "520B6": {
            "name": "EPS_solar",
            "notes": "The first six bytes are reported as the integer readings "
                     "in the example table. Their voltage calibration is unknown. "
                     "The final two bytes change format within this backup; no "
                     "angle interpretation is selected automatically.",
            "fields": {
                "v_solar_bottom": field(0, confidence="raw_scale_unconfirmed"),
                "v_solar_Yminus": field(1, confidence="raw_scale_unconfirmed"),
                "v_solar_Y": field(2, confidence="raw_scale_unconfirmed"),
                "v_solar_Xminus": field(3, confidence="raw_scale_unconfirmed"),
                "v_solar_X": field(4, confidence="raw_scale_unconfirmed"),
                "v_solar_top": field(5, confidence="raw_scale_unconfirmed"),
                "angulo": field(6, 2, kind="unknown", confidence="unconfirmed",
                                candidates={
                                    "byte_6_only": field(6),
                                    "unsigned_16_big_endian": field(6, 2),
                                    "unsigned_16_little_endian": field(
                                        6, 2, byte_order="little"),
                                }),
            },
        },
        "F800": {
            "name": "OBD_cycles",
            "notes": "Fields follow the table byte by byte. The eight-bit cycle "
                     "value is not unwrapped. This ID is absent in the supplied "
                     "backup; ID 0 is a different ID and is ignored.",
            "fields": {
                **{f"{i:02}": field(i, confidence="byte_value")
                   for i in range(7)},
                "ciclos": field(7, confidence="table_based"),
            },
        },
        "3006": {
            "name": "OBD_status",
            "notes": "Raw byte values; STATUS bit meanings are not supplied.",
            "fields": {
                "STATUS": field(0, confidence="byte_value"),
                **{f"{i:02}": field(i, confidence="byte_value")
                   for i in range(1, 8)},
            },
        },
        "1F864": {
            "name": "BLDC_X",
            "notes": "Four likely signed 16-bit words. Both byte orders occur "
                     "in the backup. Units, scale, and active firmware layout "
                     "are unconfirmed. Identical candidates can be reported "
                     "directly; other values remain null.",
            "fields": {
                "MeasuredSpeed": word_candidates(0),
                "RefSpeed": word_candidates(2),
                "MeasuredCurrent": word_candidates(4),
                "RefTorque": word_candidates(6),
            },
        },
        "4F8A0": {
            "name": "ACS_environment",
            "notes": "Axes are byte/10 to match the example table; their units "
                     "and negative-value encoding are unconfirmed. Temperature "
                     "and pressure are big-endian words /10. Positive ACS "
                     "temperatures support this layout; signedness is not "
                     "verified. Humidity is an unscaled percentage.",
            "fields": {
                "aX": field(0, scale=0.1, confidence="scale_inferred_units_unknown"),
                "aY": field(1, scale=0.1, confidence="scale_inferred_units_unknown"),
                "aZ": field(2, scale=0.1, confidence="scale_inferred_units_unknown"),
                "temp": field(3, 2, scale=0.1, unit="degC",
                              expected_range=[-40, 125]),
                "press": field(5, 2, scale=0.1, unit="hPa",
                               expected_range=[300, 1100]),
                "umidade": field(7, unit="%", expected_range=[0, 100]),
            },
        },
        "408A2": {
            "name": "ACS_control",
            "notes": "Four signed big-endian 16-bit words, without additional "
                     "scaling. Azimuth samples such as 90, 180 and -111 support "
                     "this byte order. Physical units remain unconfirmed.",
            "fields": {
                "Esforco_PID": field(0, 2, "int"),
                "Setpoint_atitude": field(2, 2, "int"),
                "Azimute_satelital": field(4, 2, "int"),
                "Vel_angular_Azim": field(6, 2, "int"),
            },
        },
        "6F8C8": {
            "name": "TTC_GPS",
            "notes": "Nonzero frames contain 00 17 xx xx / 00 2E xx xx. The "
                     "degree/fraction scaling and hemisphere encoding cannot "
                     "be established from this backup. Raw interpretations "
                     "are provided instead of asserting coordinates. A zero "
                     "payload does not establish a GPS fix.",
            "fields": {
                name: field(start, 4, kind="unknown", confidence="unconfirmed",
                            candidates={
                                "unsigned_32_big_endian": field(start, 4),
                                "unsigned_32_little_endian": field(
                                    start, 4, byte_order="little"),
                                "first_unsigned_16_big_endian": field(start, 2),
                                "last_unsigned_16_big_endian": field(start + 2, 2),
                            })
                for name, start in [("lat", 0), ("long", 4)]
            },
        },
    },
}

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
CAN_ID_PATTERN = re.compile(r"(?:0[xX])?([0-9a-fA-F]{1,8})\Z")
PAYLOAD_PATTERN = re.compile(r"[0-9a-fA-F]{16}\Z")


def normalize_id(value):
    match = CAN_ID_PATTERN.fullmatch(value.strip())
    if not match or int(match.group(1), 16) > 0x1FFFFFFF:
        raise ValueError("ID must be a hexadecimal CAN identifier (up to 29 bits)")
    return f"{int(match.group(1), 16):X}"


def timestamp_iso(timestamp, unit):
    # Integer arithmetic retains every millisecond in the source file.
    delta = (timedelta(milliseconds=timestamp) if unit == "ms"
             else timedelta(seconds=timestamp))
    return (EPOCH + delta).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def validate_field(spec, label):
    if not isinstance(spec, dict):
        raise ValueError(f"{label}: a field definition must be an object")
    start, length = spec.get("offset"), spec.get("length", 1)
    if (type(start) is not int or type(length) is not int or start < 0
            or length < 1 or start + length > 8):
        raise ValueError(f"{label}: offset/length must lie within eight bytes")
    if spec.get("kind", "uint") not in ("uint", "int", "float", "unknown"):
        raise ValueError(f"{label}: kind must be uint, int, float or unknown")
    if spec.get("byte_order", "big") not in ("big", "little"):
        raise ValueError(f"{label}: byte_order must be big or little")
    if spec.get("kind") == "float" and length not in (4, 8):
        raise ValueError(f"{label}: float fields require four or eight bytes")
    for key in ("scale", "add"):
        number = spec.get(key, 1 if key == "scale" else 0)
        if (isinstance(number, bool) or not isinstance(number, (int, float))
                or not math.isfinite(number)):
            raise ValueError(f"{label}: {key} must be finite and numeric")
    if "expected_range" in spec:
        limits = spec["expected_range"]
        if (not isinstance(limits, list) or len(limits) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not math.isfinite(v) for v in limits)
                or limits[0] > limits[1]):
            raise ValueError(f"{label}: expected_range must be [minimum, maximum]")
    candidates = spec.get("candidates", {})
    if not isinstance(candidates, dict):
        raise ValueError(f"{label}: candidates must be an object")
    for name, candidate in candidates.items():
        if candidate.get("kind") == "unknown":
            raise ValueError(f"{label}: nested unknown candidates are unsupported")
        validate_field(candidate, f"{label}.{name}")


def validate_config(config):
    if not isinstance(config, dict) or config.get("config_version") != 1:
        raise ValueError("config_version must be 1")
    definitions = config.get("message_types")
    if not isinstance(definitions, dict) or not definitions:
        raise ValueError("message_types must be a nonempty object")
    for cid, definition in definitions.items():
        if normalize_id(cid) != cid:
            raise ValueError(f"Use canonical uppercase hexadecimal ID {cid!r}")
        if not isinstance(definition, dict) or not isinstance(definition.get("fields"), dict):
            raise ValueError(f"{cid}: fields must be an object")
        for name, spec in definition["fields"].items():
            validate_field(spec, f"{cid}.{name}")


def decode_value(payload, spec):
    start, length = spec["offset"], spec.get("length", 1)
    raw_bytes = payload[start:start + length]
    kind = spec.get("kind", "uint")
    byte_order = spec.get("byte_order", "big")
    if kind == "float":
        fmt = (">" if byte_order == "big" else "<") + ("f" if length == 4 else "d")
        raw_value = struct.unpack(fmt, raw_bytes)[0]
    else:
        raw_value = int.from_bytes(raw_bytes, byte_order, signed=(kind == "int"))
    value = raw_value * spec.get("scale", 1) + spec.get("add", 0)
    if not math.isfinite(value):
        raise ValueError("Decoded field is NaN or infinite")
    return round(value, 12) if isinstance(value, float) else value


def decode_payload(can_id, payload, config=None):
    """Decode an eight-byte payload; callable from a live LoRa receiver too."""
    definitions = (config or DEFAULT_CONFIG)["message_types"]
    can_id = normalize_id(can_id)
    if can_id not in definitions:
        raise ValueError(f"Unsupported CAN ID {can_id}")
    if len(payload) != 8:
        raise ValueError("Payload must contain exactly eight bytes")
    decoded, candidates, unresolved, warnings = {}, {}, [], []
    for name, spec in definitions[can_id]["fields"].items():
        if spec.get("kind") == "unknown":
            options = {label: decode_value(payload, candidate)
                       for label, candidate in spec.get("candidates", {}).items()}
            candidates[name] = options
            if spec.get("resolve_if_equal") and options and len(set(options.values())) == 1:
                decoded[name] = next(iter(options.values()))
            else:
                decoded[name] = None
                unresolved.append(name)
        else:
            value = decode_value(payload, spec)
            decoded[name] = value
            if "expected_range" in spec:
                lower, upper = spec["expected_range"]
                if not lower <= value <= upper:
                    warnings.append(f"{name}: {value} is outside [{lower}, {upper}] "
                                    "for the inferred layout; raw data retained")
    result = {"decoded": decoded}
    if candidates:
        result["candidates"] = candidates
    if unresolved:
        result["unresolved_fields"] = unresolved
    if warnings:
        result["warnings"] = warnings
    return result


def decode_csv(input_path, config=None, timestamp_unit="ms"):
    config = DEFAULT_CONFIG if config is None else config
    validate_config(config)
    if timestamp_unit not in ("ms", "s"):
        raise ValueError("timestamp_unit must be ms or s")
    groups = {
        cid: {"name": definition.get("name", cid),
              "notes": definition.get("notes", ""),
              "field_definitions": definition["fields"],
              "record_count": 0, "records": []}
        for cid, definition in config["message_types"].items()
    }
    stats = dict(input_rows=0, decoded_rows=0, ignored_rows=0, rejected_rows=0,
                 normalized_nul_rows=0, records_with_unresolved_fields=0,
                 records_with_warnings=0, timestamp_regressions_in_csv=0)
    ignored_ids, rejected = Counter(), []
    previous_timestamp, minimum, maximum = None, None, None
    csv.field_size_limit(16 * 1024 * 1024)
    with Path(input_path).open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, strict=True)
        if not reader.fieldnames:
            raise ValueError("CSV is empty or has no header")
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        if len(reader.fieldnames) != 3 or set(reader.fieldnames) != {"ID", "Data", "Timestamp"}:
            raise ValueError("CSV header must contain exactly ID,Data,Timestamp")
        for row in reader:
            stats["input_rows"] += 1
            line_number = reader.line_num
            try:
                if None in row or any(row.get(key) is None for key in ("ID", "Data", "Timestamp")):
                    raise ValueError("CSV row does not contain exactly three columns")
                # Strip only padding at field boundaries, not corruption inside a field.
                clean = {key: value.strip("\x00 \t\r\n") for key, value in row.items()}
                had_nul_padding = any("\x00" in row[key] and row[key] != clean[key]
                                      for key in clean)
                cid = normalize_id(clean["ID"])
                if had_nul_padding:
                    stats["normalized_nul_rows"] += 1
                if cid not in groups:
                    ignored_ids[cid] += 1
                    stats["ignored_rows"] += 1
                    continue
                data_hex = clean["Data"].removeprefix("0x").removeprefix("0X")
                if not PAYLOAD_PATTERN.fullmatch(data_hex):
                    raise ValueError("Data must contain exactly 16 hexadecimal digits (8 bytes)")
                if not re.fullmatch(r"[0-9]+", clean["Timestamp"]):
                    raise ValueError("Timestamp must be a nonnegative integer")
                timestamp = int(clean["Timestamp"])
                record = dict(source_row=line_number, timestamp=timestamp,
                              timestamp_utc=timestamp_iso(timestamp, timestamp_unit),
                              data=data_hex.upper())
                record.update(decode_payload(cid, bytes.fromhex(data_hex), config))
                if had_nul_padding:
                    record.setdefault("warnings", []).append("Removed boundary NUL padding from CSV field")
            except (ValueError, OverflowError, struct.error) as exc:
                stats["rejected_rows"] += 1
                rejected.append(dict(source_row=line_number, reason=str(exc), raw_columns=row))
                continue
            groups[cid]["records"].append(record)
            stats["decoded_rows"] += 1
            stats["records_with_unresolved_fields"] += bool(record.get("unresolved_fields"))
            stats["records_with_warnings"] += bool(record.get("warnings"))
            if previous_timestamp is not None and timestamp < previous_timestamp:
                stats["timestamp_regressions_in_csv"] += 1
            previous_timestamp = timestamp
            minimum = timestamp if minimum is None else min(minimum, timestamp)
            maximum = timestamp if maximum is None else max(maximum, timestamp)
    for group in groups.values():
        group["record_count"] = len(group["records"])
    assert stats["input_rows"] == stats["decoded_rows"] + stats["ignored_rows"] + stats["rejected_rows"]
    return {
        "schema_version": 1,
        "source_file": Path(input_path).name,
        "timestamp_unit": timestamp_unit,
        "timestamp_meaning": "Base-station read time, as supplied; not assumed CAN transmit time",
        "record_order": "Original CSV order within each ID; no deduplication or resampling",
        "layout_basis": config.get("layout_basis", "User-supplied configuration"),
        "summary": stats,
        "decoded_time_range_utc": {
            "start": timestamp_iso(minimum, timestamp_unit) if minimum is not None else None,
            "end": timestamp_iso(maximum, timestamp_unit) if maximum is not None else None,
        },
        "missing_requested_ids": [cid for cid, group in groups.items() if not group["records"]],
        "ignored_id_counts": dict(sorted(ignored_ids.items())),
        "rejected_rows": rejected,
        "message_types": groups,
    }


def write_json(path, content, pretty=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(content, handle, ensure_ascii=False, allow_nan=False,
                  indent=2 if pretty else None,
                  separators=None if pretty else (",", ":"))
        handle.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv_file", nargs="?", type=Path, default=Path("data/can_backup.csv"))
    parser.add_argument("-o", "--output", type=Path, default=Path("data/can_decoded.json"))
    parser.add_argument("--split-dir", type=Path, help="Also write one JSON file per supported CAN ID")
    parser.add_argument("--timestamp-unit", choices=("ms", "s"), default="ms")
    parser.add_argument("--config", type=Path, help="JSON field definitions; replaces the default definitions")
    parser.add_argument("--write-config", type=Path, help="Write editable default field definitions")
    parser.add_argument("--pretty", action="store_true", help="Indent JSON output (larger files)")
    args = parser.parse_args(argv)
    if not args.csv_file and not args.write_config:
        parser.error("Supply csv_file, or use --write-config")
    try:
        config = DEFAULT_CONFIG
        if args.config:
            with args.config.open(encoding="utf-8") as handle:
                config = json.load(handle)
        validate_config(config)
        # Avoid accidentally overwriting an input or colliding output filenames.
        outputs = [args.output] if args.csv_file else []
        if args.write_config:
            outputs.append(args.write_config)
        if args.csv_file and args.split_dir:
            outputs.extend(args.split_dir / f"can_{cid}.json" for cid in config["message_types"])
        inputs = [p.resolve() for p in (args.csv_file, args.config) if p is not None]
        resolved_outputs = [p.resolve() for p in outputs]
        if any(p in inputs for p in resolved_outputs) or len(set(resolved_outputs)) != len(resolved_outputs):
            raise ValueError("Input and output paths must be different, with no output collisions")
        if args.write_config:
            write_json(args.write_config, config, pretty=True)
        if not args.csv_file:
            return 0
        document = decode_csv(args.csv_file, config, args.timestamp_unit)
        write_json(args.output, document, args.pretty)
        if args.split_dir:
            for cid, group in document["message_types"].items():
                per_id = {key: document[key] for key in (
                    "schema_version", "source_file", "timestamp_unit", "timestamp_meaning",
                    "record_order", "layout_basis")}
                per_id.update(can_id=cid, **group)
                write_json(args.split_dir / f"can_{cid}.json", per_id, args.pretty)
        print(json.dumps(document["summary"], indent=2))
        for cid, group in document["message_types"].items():
            print(f"{cid:>5}: {group['record_count']:>6} records ({group['name']})")
        if document["missing_requested_ids"]:
            print("Absent IDs: " + ", ".join(document["missing_requested_ids"]))
        return 0
    except (OSError, UnicodeError, csv.Error, ValueError, OverflowError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
