export type LatLon = [number, number];

export interface RoutePoint {
  lat: number;
  lon: number;
  altitude: number;
  speed: number;
  heading: number;
  timestamp: number;
}

export interface RawTrajectoryPoint extends RoutePoint {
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
  searchArea: LatLon[] | null;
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
