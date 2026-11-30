import type { LatLon } from "../types";

// WGS84 direct geodesic (Vincenty). The notebook uses pyproj.Geod when available;
// this implementation provides the same Earth ellipsoid without a browser dependency.
const WGS84_A = 6_378_137;
const WGS84_F = 1 / 298.257223563;
const WGS84_B = WGS84_A * (1 - WGS84_F);
const EARTH_MEAN_RADIUS_M = 6_371_008.8;

const toRad = (degrees: number) => (degrees * Math.PI) / 180;
const toDeg = (radians: number) => (radians * 180) / Math.PI;
const normalizeLongitude = (lon: number) => ((lon + 540) % 360) - 180;

/** Move from a latitude/longitude along a true bearing by a distance in metres. */
export function geodesicForward(
  lat: number,
  lon: number,
  bearingDeg: number,
  distanceM: number,
): LatLon {
  if (![lat, lon, bearingDeg, distanceM].every(Number.isFinite) || distanceM < 0) {
    throw new RangeError("Invalid geodesic parameters");
  }
  if (distanceM === 0) return [lat, lon];

  const alpha1 = toRad(bearingDeg);
  const phi1 = toRad(lat);
  const tanU1 = (1 - WGS84_F) * Math.tan(phi1);
  const cosU1 = 1 / Math.sqrt(1 + tanU1 * tanU1);
  const sinU1 = tanU1 * cosU1;
  const sinAlpha1 = Math.sin(alpha1);
  const cosAlpha1 = Math.cos(alpha1);
  const sigma1 = Math.atan2(tanU1, cosAlpha1);
  const sinAlpha = cosU1 * sinAlpha1;
  const cosSqAlpha = 1 - sinAlpha * sinAlpha;
  const uSq = (cosSqAlpha * (WGS84_A ** 2 - WGS84_B ** 2)) / WGS84_B ** 2;
  const A = 1 + (uSq / 16384) *
    (4096 + uSq * (-768 + uSq * (320 - 175 * uSq)));
  const B = (uSq / 1024) *
    (256 + uSq * (-128 + uSq * (74 - 47 * uSq)));

  let sigma = distanceM / (WGS84_B * A);
  let converged = false;
  for (let iteration = 0; iteration < 100; iteration++) {
    const cos2SigmaM = Math.cos(2 * sigma1 + sigma);
    const sinSigma = Math.sin(sigma);
    const cosSigma = Math.cos(sigma);
    const deltaSigma = B * sinSigma *
      (cos2SigmaM + (B / 4) *
        (cosSigma * (-1 + 2 * cos2SigmaM ** 2) -
          (B / 6) * cos2SigmaM * (-3 + 4 * sinSigma ** 2) *
          (-3 + 4 * cos2SigmaM ** 2)));
    const next = distanceM / (WGS84_B * A) + deltaSigma;
    if (Math.abs(next - sigma) < 1e-12) {
      sigma = next;
      converged = true;
      break;
    }
    sigma = next;
  }

  if (!converged) {
    // Very long pathological paths are not expected for the glide footprint.
    const delta = distanceM / EARTH_MEAN_RADIUS_M;
    const phi2 = Math.asin(
      Math.sin(phi1) * Math.cos(delta) +
      Math.cos(phi1) * Math.sin(delta) * cosAlpha1,
    );
    const lambda2 = toRad(lon) + Math.atan2(
      sinAlpha1 * Math.sin(delta) * Math.cos(phi1),
      Math.cos(delta) - Math.sin(phi1) * Math.sin(phi2),
    );
    return [toDeg(phi2), normalizeLongitude(toDeg(lambda2))];
  }

  const sinSigma = Math.sin(sigma);
  const cosSigma = Math.cos(sigma);
  const cos2SigmaM = Math.cos(2 * sigma1 + sigma);
  const temp = sinU1 * sinSigma - cosU1 * cosSigma * cosAlpha1;
  const phi2 = Math.atan2(
    sinU1 * cosSigma + cosU1 * sinSigma * cosAlpha1,
    (1 - WGS84_F) * Math.sqrt(sinAlpha * sinAlpha + temp * temp),
  );
  const lambda = Math.atan2(
    sinSigma * sinAlpha1,
    cosU1 * cosSigma - sinU1 * sinSigma * cosAlpha1,
  );
  const C = (WGS84_F / 16) * cosSqAlpha *
    (4 + WGS84_F * (4 - 3 * cosSqAlpha));
  const L = lambda - (1 - C) * WGS84_F * sinAlpha *
    (sigma + C * sinSigma *
      (cos2SigmaM + C * cosSigma * (-1 + 2 * cos2SigmaM ** 2)));

  return [toDeg(phi2), normalizeLongitude(lon + toDeg(L))];
}

/** Ideal circular reach envelope; [latitude, longitude], closed polygon. */
export function geodesicCircle(
  center: LatLon,
  radiusM: number,
  segments = 144,
): LatLon[] {
  if (radiusM <= 0 || !Number.isFinite(radiusM)) return [];
  const points: LatLon[] = [];
  for (let i = 0; i < segments; i++) {
    points.push(geodesicForward(center[0], center[1], (360 * i) / segments, radiusM));
  }
  return points;
}
