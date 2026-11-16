export type LatLon = [number, number];

export interface RoutePoint {
  lat: number;
  lon: number;
  /** Geometric altitude, metres (converted once from feet on ingestion). */
  altitude: number;
  /** Assumed to be metres per second as supplied by the source. */
  speed: number;
  heading: number;
  timestamp: number;
}

/** Record received from Supabase or backup CSV; altitude is in FEET. */
export interface RawTrajectoryPoint {
  lat: number;
  lon: number;
  altitude: number;
  speed: number;
  heading: number;
  timestamp: number;
  pred: boolean;
}

export interface RawPlane {
  icao: string;
  callsign: string;
  trajectory?: RawTrajectoryPoint[] | null;
}

export interface Plane {
  icao: string;
  callsign: string;
  time: number | string | null;
  routePoints: RoutePoint[];
  predPoints: RoutePoint[];
}

export interface Airport {
  id: string;
  name: string;
  lat: number;
  lon: number;
}

export interface MapLayerVisibility {
  planes: boolean;
  airports: boolean;
  predictedRoute: boolean;
  traveledRoute: boolean;
  searchAreas: boolean;
  allRoutes: boolean;
}

export type Selection =
  | { kind: "plane"; plane: Plane }
  | { kind: "airport"; airport: Airport };
