import type { Plane, RawPlane, RawTrajectoryPoint, RoutePoint } from "../types";
import {
  dateToUnixSeconds,
  dateTimeToUnixSeconds,
  dateAfterToUnixSeconds,
} from "./format";
import Papa from 'papaparse';

const env = import.meta.env;

/** Normalize identifiers so capitalization/whitespace cannot create distinct flights. */
function normalizeIdentifier(value: string | null | undefined): string {
  return (value ?? "").trim().toUpperCase();
}

/** Stable identity for a flight: ICAO24 + callsign, not ICAO24 alone. */
export function getPlaneKey(plane: Pick<Plane, "icao" | "callsign">): string {
  return JSON.stringify([
    normalizeIdentifier(plane.icao),
    normalizeIdentifier(plane.callsign),
  ]);
}

// Both the Supabase JSON and backup CSV pass through this SAME normalization.
// Raw altitude is in FEET; the rest of the app receives metres only.
export const FEET_TO_METERS = 0.3048;

function finiteNumber(value: unknown): number | null {
  if (value === null || value === undefined || value === "") return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function normalizeTrajectoryPoint(raw: RawTrajectoryPoint): RoutePoint | null {
  const lat = finiteNumber(raw.lat);
  const lon = finiteNumber(raw.lon);
  const altitudeFt = finiteNumber(raw.altitude);
  const speed = finiteNumber(raw.speed);
  const heading = finiteNumber(raw.heading);
  const rawTimestamp = finiteNumber(raw.timestamp);

  // Reject incomplete positions rather than allowing null to become 0 m.
  if (
    lat === null || lon === null || altitudeFt === null ||
    speed === null || heading === null || rawTimestamp === null ||
    lat < -90 || lat > 90 || lon < -180 || lon > 180
  ) return null;

  return {
    lat,
    lon,
    altitude: altitudeFt * FEET_TO_METERS, // once, at ingestion
    speed,
    heading,
    // Support the two timestamp units seen in trajectory data.
    timestamp: rawTimestamp >= 1e12 ? rawTimestamp / 1_000 : rawTimestamp,
  };
}

export function normalizePlanes(
  raw: RawPlane[],
  startDate?: string,
  endDate?: string,
): Plane[] {
  const startTimestamp = startDate
    ? startDate.includes("T")
      ? dateTimeToUnixSeconds(startDate)
      : dateToUnixSeconds(startDate)
    : undefined;

  const endTimestamp = endDate
    ? endDate.includes("T")
      ? dateTimeToUnixSeconds(endDate) +
        (endDate.split("T")[1].split(":").length >= 3 ? 1 : 60)
      : dateAfterToUnixSeconds(endDate)
    : undefined;

  return raw.map((plane) => {
    const points = (Array.isArray(plane.trajectory) ? plane.trajectory : [])
      .map((rawPoint) => ({
        point: normalizeTrajectoryPoint(rawPoint),
        predicted: rawPoint.pred === true,
      }))
      .filter((item): item is { point: RoutePoint; predicted: boolean } =>
        item.point !== null &&
        (startTimestamp === undefined || item.point.timestamp >= startTimestamp) &&
        (endTimestamp === undefined || item.point.timestamp < endTimestamp),
      )
      .sort((a, b) => a.point.timestamp - b.point.timestamp);

    const routePoints = points.filter((item) => !item.predicted).map((item) => item.point);
    const predPoints = points.filter((item) => item.predicted).map((item) => item.point);

    return {
      icao: normalizeIdentifier(plane.icao),
      callsign: normalizeIdentifier(plane.callsign),
      time: routePoints.at(-1)?.timestamp ?? null,
      routePoints,
      predPoints,
    };
  });
}

// Add a parameter or check for loading from the local CSV backup
export async function fetchRawPlanes(useBackup = false): Promise<RawPlane[]> {
  if (useBackup) {
    try {
      const res = await fetch(`${import.meta.env.BASE_URL}trajectory_backup.csv`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const csvText = await res.text();
      
      // Parse CSV using papaparse or custom parser since trajectory column is JSON string
      const parsed = Papa.parse<any>(csvText, { header: true, skipEmptyLines: true });
      return parsed.data.map((row) => ({
        icao: row.icao,
        callsign: row.callsign,
        trajectory: typeof row.trajectory === "string" ? JSON.parse(row.trajectory) : row.trajectory,
      }));
    } catch (err) {
      console.warn("Unable to load backup CSV plane data:", err);
      return [];
    }
  }

  const apiUrl: string | undefined = env.VITE_SUPABASE_URL;

  const headers: Record<string, string> = {};
  if (env.VITE_SUPABASE_API_KEY) headers["apikey"] = env.VITE_SUPABASE_API_KEY;
  if (env.VITE_SUPABASE_AUTHORIZATION) {
    headers["Authorization"] = `Bearer ${env.VITE_SUPABASE_AUTHORIZATION}`;
  }

  try {
    const res = await fetch(`${apiUrl}/rest/v1/trajectory`, {
      headers,
      signal: AbortSignal.timeout(5000),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const payload: unknown = await res.json();
    return Array.isArray(payload) ? (payload as RawPlane[]) : [];
  } catch (err) {
    console.warn("Unable to fetch remote plane data", err);
    return [];
  }
}

export async function loadPlanes(
  startDate?: string,
  endDate?: string,
  useBackup = false,
): Promise<Plane[]> {
  return normalizePlanes(
    await fetchRawPlanes(useBackup),
    startDate,
    endDate,
  );
}
