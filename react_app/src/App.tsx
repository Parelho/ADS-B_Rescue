import { useCallback, useEffect, useMemo, useState } from "react";
import { RotateCw } from "lucide-react";
import "leaflet/dist/leaflet.css";
import "./App.css";
import type { Airport, MapLayerVisibility, Plane, Selection } from "./types";
import { useAirports, usePlanes } from "./hooks/useData";
import PlaneMap, { type FocusRequest } from "./components/PlaneMap";
import SearchBox from "./components/SearchBox";
import InfoPanel from "./components/InfoPanel";
import DateRangePicker from "./components/DateRangePicker";
import MapLayerFilter from "./components/MapLayerFilter";
import { getPlaneKey } from "./lib/planes";

const DEFAULT_LAYER_VISIBILITY: MapLayerVisibility = {
  planes: true,
  airports: true,
  predictedRoute: true,
  traveledRoute: true,
  searchAreas: true,
  allRoutes: false,
};

export default function App() {
  const [startDateTime, setStartDateTime] = useState("");
  const [endDateTime, setEndDateTime] = useState("");
  const [useBackup, setUseBackup] = useState(false);
  const { planes, loading, refresh, lastUpdatedAt } = usePlanes(
    startDateTime,
    endDateTime,
    useBackup,
  );
  const { airports, error: airportsError } = useAirports();
  const [selection, setSelection] = useState<Selection | null>(null);
  const [selectedPointIndex, setSelectedPointIndex] = useState(0);
  const [layerVisibility, setLayerVisibility] = useState(DEFAULT_LAYER_VISIBILITY);
  const [focus, setFocus] = useState<FocusRequest | null>(null);
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    if (!lastUpdatedAt) return;

    setNow(Date.now());
    const interval = window.setInterval(() => setNow(Date.now()), 60_000);
    return () => window.clearInterval(interval);
  }, [lastUpdatedAt]);

  const requestFocus = useCallback(
    (lat: number, lon: number, minZoom?: number) =>
      setFocus((prev) => ({ lat, lon, minZoom, nonce: (prev?.nonce ?? 0) + 1 })),
    [],
  );

  const selectPlane = useCallback(
    (plane: Plane, minZoom?: number) => {
      if (plane.routePoints.length === 0) return;
  
      const lastIndex = plane.routePoints.length - 1;
      const last = plane.routePoints[lastIndex];
  
      // Start at the most recent trajectory point.
      setSelectedPointIndex(lastIndex);
      setSelection({ kind: "plane", plane });
  
      requestFocus(last.lat, last.lon, minZoom);
    },
    [requestFocus],
  );

  const selectAirport = useCallback(
    (airport: Airport) => {
      setSelectedPointIndex(0);
      setSelection({ kind: "airport", airport });
      requestFocus(airport.lat, airport.lon);
    },
    [requestFocus],
  );

  const clearSelection = useCallback(() => {
    setSelection(null);
    setSelectedPointIndex(0);
  }, []);

  // Only planes that have a position on the map are searchable.
  const searchOptions = useMemo(() => {
    const byKey = new Map<
      string,
      { key: string; icao: string; callsign: string; label: string }
    >();

    for (const plane of planes) {
      if (!plane.icao || plane.routePoints.length === 0) continue;
      const key = getPlaneKey(plane);
      const callsign = plane.callsign.trim();
      byKey.set(key, {
        key,
        icao: plane.icao,
        callsign,
        label: callsign ? `${plane.icao} — ${callsign}` : plane.icao,
      });
    }

    return [...byKey.values()];
  }, [planes]);

  const handleSearchSelect = (key: string) => {
    const plane = planes.find((p) => getPlaneKey(p) === key);
    if (plane) selectPlane(plane, 6);
  };

  // After a refresh, keep the selection only if that plane still exists (using the fresh data).
  const currentSelection = useMemo<Selection | null>(() => {
    if (selection?.kind !== "plane") return selection;
    const selectedKey = getPlaneKey(selection.plane);
    const fresh = planes.find((p) => getPlaneKey(p) === selectedKey);
    return fresh && fresh.routePoints.length > 0
      ? { kind: "plane", plane: fresh }
      : null;
  }, [selection, planes]);

  const effectivePointIndex =
  currentSelection?.kind === "plane"
    ? Math.min(
        Math.max(selectedPointIndex, 0),
        currentSelection.plane.routePoints.length - 1,
      )
    : 0;

  const minutesSinceUpdate = lastUpdatedAt
    ? Math.floor((now - lastUpdatedAt.getTime()) / 60_000)
    : null;

  return (
    <div className="flex h-screen flex-col gap-2.5 bg-gray-200 p-2.5 font-[Arial,sans-serif] text-gray-800">
      <header className="grid grid-cols-[1fr_auto_1fr] items-center gap-2.5 max-[800px]:grid-cols-1">
        <div className="flex items-center gap-2.5 max-[800px]:justify-center">
          <button
            className="flex h-11 w-11 shrink-0 items-center justify-center rounded-full border-2 border-gray-300 bg-white text-[#0d47ff] hover:bg-gray-100 active:bg-gray-200 disabled:cursor-default disabled:bg-gray-100"
            onClick={refresh}
            disabled={loading}
            aria-label={loading ? "Atualizando dados" : "Atualizar dados"}
            title={loading ? "Atualizando dados" : "Atualizar dados"}
          >
            <RotateCw
              className={`h-5 w-5 ${loading ? "animate-spin" : ""}`}
              aria-hidden="true"
            />
          </button>
          <button
            className={`px-3 h-11 rounded-full border-2 text-xs font-semibold transition-colors ${
              useBackup
                ? "border-amber-500 bg-amber-50 text-amber-700 hover:bg-amber-100"
                : "border-gray-300 bg-white text-gray-700 hover:bg-gray-100"
            }`}
            onClick={() => setUseBackup((prev) => !prev)}
            title="Alternar entre Supabase e o arquivo CSV de backup"
          >
            {useBackup ? "Usando CSV (Backup)" : "Usando Supabase"}
          </button>
          <span
            className="whitespace-nowrap text-sm text-gray-600 max-[800px]:text-xs"
            aria-live="polite"
          >
            {minutesSinceUpdate === null
              ? "Aguardando atualização"
              : minutesSinceUpdate === 0
                ? "Atualizado agora"
                : `Atualizado há ${minutesSinceUpdate} ${minutesSinceUpdate === 1 ? "minuto" : "minutos"}`}
          </span>
        </div>

        <div className="flex items-center gap-2.5 justify-self-center">
          <SearchBox options={searchOptions} onSelect={handleSearchSelect} />
          <DateRangePicker
            onApply={(startDateTime, endDateTime) => {
              setStartDateTime(startDateTime);
              setEndDateTime(endDateTime);
            }}
          />
          <MapLayerFilter
            visibility={layerVisibility}
            onChange={setLayerVisibility}
          />
        </div>
      </header>

      {airportsError && (
        <div
          className="rounded-lg border border-amber-500 bg-amber-100 px-3 py-2 text-sm"
          role="alert"
        >
          Não foi possível carregar airports.csv ({airportsError}). Coloque o arquivo em
          <code> public/airports.csv</code>.
        </div>
      )}

      <main className="flex min-h-0 flex-1 gap-2.5 max-[800px]:flex-col">
        <PlaneMap
          planes={planes}
          airports={airports}
          selection={currentSelection}
          focus={focus}
          layerVisibility={layerVisibility}
          selectedPointIndex={effectivePointIndex}
          onSelectPlane={(p) => selectPlane(p)}
          onSelectAirport={selectAirport}
          onClearSelection={clearSelection}
        />

        <InfoPanel
          selection={currentSelection}
          airports={airports}
          refreshing={loading}
          selectedPointIndex={effectivePointIndex}
          onSelectedPointIndexChange={setSelectedPointIndex}
          onClearSelection={clearSelection}
        />
      </main>
    </div>
  );
}
