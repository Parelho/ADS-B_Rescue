import type { LatLon, RoutePoint } from "../types";
import { geodesicCircle, geodesicForward } from "./geo";

/** Nominal hypothetical scenario from sections 10–12 of predict_flight_tcc(2).ipynb. */
export const GLIDE_RATIO = 15; // the ONLY L/D ratio used in this app
export const GLIDE_SPEED_FACTOR = 0.75;
export const MIN_GLIDE_AIRSPEED_MPS = 80;
export const MAX_GLIDE_AIRSPEED_MPS = 220;
export const TERRAIN_ELEVATION_M = 0; // nominal sea level; not a terrain model!
export const WIND_EAST_MPS = 0;
export const WIND_NORTH_MPS = 0;

export interface GlideEstimate {
  heightAboveTerrainProxyM: number;
  airspeedProxyMps: number;
  descentRateMps: number;
  glideTimeMin: number;
  airRangeKm: number;
  straightGroundDistanceKm: number;
  circularAreaKm2: number;
  footprintCenter: LatLon;
  straightEndpoint: LatLon;
  circle: LatLon[];
}

/**
 * Simplified reach envelope after a hypothetical total loss of thrust.
 * Inputs are ALWAYS in SI: point.altitude was converted from feet at ingestion,
 * while speed is assumed to have already been stored in metres per second.
 *
 * The database altitude is treated as geometric altitude above sea level, NOT
 * height above actual terrain. Without a DEM we assume the terrain is at 0 m.
 * Wind is fixed at zero, so the glide envelope is centred at the last point.
 * This is not an impact probability, nor a calibrated search-and-rescue area.
 */
export function calculateGlideEstimate(point: RoutePoint): GlideEstimate | null {
  const { lat, lon, altitude, speed, heading } = point;
  if (
    ![lat, lon, altitude, speed, heading].every(Number.isFinite) ||
    lat < -89.9 || lat > 89.9 || lon < -180 || lon > 180 || speed <= 0
  ) {
    return null;
  }

  const heightAboveTerrainProxyM = Math.max(0, altitude - TERRAIN_ELEVATION_M);
  if (heightAboveTerrainProxyM === 0) return null;

  const airspeedProxyMps = Math.min(
    MAX_GLIDE_AIRSPEED_MPS,
    Math.max(MIN_GLIDE_AIRSPEED_MPS, speed * GLIDE_SPEED_FACTOR),
  );
  const airRangeM = heightAboveTerrainProxyM * GLIDE_RATIO;
  const glideTimeSeconds = airRangeM / airspeedProxyMps;
  const theta = (heading * Math.PI) / 180;

  const groundEastM = airRangeM * Math.sin(theta) + WIND_EAST_MPS * glideTimeSeconds;
  const groundNorthM = airRangeM * Math.cos(theta) + WIND_NORTH_MPS * glideTimeSeconds;
  const straightGroundDistanceM = Math.hypot(groundEastM, groundNorthM);
  const groundBearingDeg = (Math.atan2(groundEastM, groundNorthM) * 180 / Math.PI + 360) % 360;
  const straightEndpoint = geodesicForward(lat, lon, groundBearingDeg, straightGroundDistanceM);

  const driftEastM = WIND_EAST_MPS * glideTimeSeconds;
  const driftNorthM = WIND_NORTH_MPS * glideTimeSeconds;
  const driftM = Math.hypot(driftEastM, driftNorthM);
  const driftHeading = (Math.atan2(driftEastM, driftNorthM) * 180 / Math.PI + 360) % 360;
  const footprintCenter = geodesicForward(lat, lon, driftHeading, driftM);

  return {
    heightAboveTerrainProxyM,
    airspeedProxyMps,
    descentRateMps: airspeedProxyMps / GLIDE_RATIO,
    glideTimeMin: glideTimeSeconds / 60,
    airRangeKm: airRangeM / 1_000,
    straightGroundDistanceKm: straightGroundDistanceM / 1_000,
    // Same π·r² area approximation used to interpret the geodesic footprint.
    circularAreaKm2: Math.PI * (airRangeM / 1_000) ** 2,
    footprintCenter,
    straightEndpoint,
    circle: geodesicCircle(footprintCenter, airRangeM),
  };
}
