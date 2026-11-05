import type { Plane, RawPlane } from "../types";
import { makeCircle } from "./geo";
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

  return raw
    .map((p) => {
      const trajectory = (p.trajectory ?? []).filter((t) => {
        if (typeof t.timestamp !== "number") return false;

        return (
          (startTimestamp === undefined ||
            t.timestamp >= startTimestamp) &&
          (endTimestamp === undefined ||
            t.timestamp < endTimestamp)
        );
      });

      const route = trajectory.filter((pt) => pt.pred === false);
      const routePoints = route.map((pt) => ({
        lat: pt.lat,
        lon: pt.lon,
        altitude: pt.altitude,
        speed: pt.speed,
        heading: pt.heading,
        timestamp: pt.timestamp,
      }));
      const predPoints = trajectory
        .filter((pt) => pt.pred === true)
        .map((pt) => ({
          lat: pt.lat,
          lon: pt.lon,
          altitude: pt.altitude,
          speed: pt.speed,
          heading: pt.heading,
          timestamp: pt.timestamp,
        }));

      const last = routePoints[routePoints.length - 1];

      return {
        icao: normalizeIdentifier(p.icao),
        callsign: normalizeIdentifier(p.callsign),
        time: route.length
          ? (route[route.length - 1].timestamp ?? null)
          : null,
        routePoints,
        predPoints,
        searchArea: last
          ? makeCircle(last.lat, last.lon, 0.08)
          : null,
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
