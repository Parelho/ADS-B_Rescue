import type { ReactNode } from "react";
import { Clock3, MapPin, X, ChevronLeft, ChevronRight } from "lucide-react";
import type { Airport, Selection } from "../types";
// import { findNearbyAirport } from "../lib/airports";
import { formatTimestamp } from "../lib/format";

interface Props {
  selection: Selection | null;
  airports: Airport[];
  refreshing: boolean;
  selectedPointIndex: number;
  onSelectedPointIndexChange: (index: number) => void;
  onClearSelection: () => void;
}

const panelClassName =
  "w-80 shrink-0 overflow-y-auto rounded-[10px] border border-gray-300 bg-[#f4f6f8] p-3 text-base max-[800px]:max-h-[35%] max-[800px]:w-full";

function DetailRow({
  label,
  value,
  icon,
}: {
  label: string;
  value: string | number;
  icon: ReactNode;
}) {
  return (
    <div className="flex min-w-0 items-center gap-3 rounded-lg border border-gray-200 bg-white p-3">
      <span
        className="flex size-10 shrink-0 items-center justify-center rounded-lg bg-blue-50 text-blue-700"
        aria-hidden="true"
      >
        {icon}
      </span>
      <div className="min-w-0">
        <div className="text-xs font-semibold uppercase tracking-wide text-gray-500">
          {label}
        </div>
        <div className="break-words text-[15px] font-medium leading-snug text-gray-900">
          {value}
        </div>
      </div>
    </div>
  );
}

export default function InfoPanel({
  selection,
  // airports,
  refreshing,
  selectedPointIndex,
  onSelectedPointIndexChange,
  onClearSelection,
}: Props) {
  if (refreshing) {
    return <aside className={panelClassName}>Atualizando dados da API...</aside>;
  }
  if (!selection) {
    return (
      <aside className={panelClassName}>
        Clique em um marcador para ver os detalhes do voo.
      </aside>
    );
  }

  const isPlane = selection.kind === "plane";
  const plane =
    selection.kind === "plane" ? selection.plane : null;

  const title =
    selection.kind === "plane"
      ? selection.plane.callsign
        ? `${selection.plane.icao} — ${selection.plane.callsign}`
        : selection.plane.icao
      : selection.airport.name;

  const routePoints = plane?.routePoints ?? [];

  const pointIndex =
    routePoints.length > 0
      ? Math.min(
          Math.max(selectedPointIndex, 0),
          routePoints.length - 1,
        )
      : -1;

  const currentPoint =
    pointIndex >= 0 ? routePoints[pointIndex] : null;

  const lat =
    selection.kind === "plane"
      ? currentPoint?.lat ?? "N/A"
      : selection.airport.lat;

  const lon =
    selection.kind === "plane"
      ? currentPoint?.lon ?? "N/A"
      : selection.airport.lon;

  // Same as the Python app: nearest airport to the *clicked marker position*.
  // const nearby = findNearbyAirport(airports, lat, lon);

  
  return (
    <aside className={panelClassName}>
      {/* Panel header */}
      <div className="mb-2 flex items-center justify-between gap-2">
        <div className="min-w-0 break-words text-[19px] font-bold">
          {title}
        </div>

        {isPlane && (
          <button
            type="button"
            className="flex size-8 shrink-0 items-center justify-center rounded-full text-gray-500 hover:bg-gray-200 hover:text-gray-900 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600"
            onClick={onClearSelection}
            aria-label="Fechar informações do avião"
            title="Fechar"
          >
            <X className="size-5" aria-hidden="true" />
          </button>
        )}
      </div>

      <hr className="mb-3 border-t border-gray-300" />

      {/* Trajectory navigation slider */}
      {isPlane && currentPoint && (
        <div className="mb-3 rounded-lg border border-gray-200 bg-white p-3">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-gray-500">
              Posição na trajetória
            </span>

            <span className="text-sm font-semibold text-blue-700 tabular-nums">
              {pointIndex + 1} / {routePoints.length}
            </span>
          </div>

          <div className="flex items-center gap-2">
            {/* Previous point */}
            <button
              type="button"
              disabled={pointIndex === 0}
              onClick={() =>
                onSelectedPointIndexChange(pointIndex - 1)
              }
              className="flex size-9 shrink-0 items-center justify-center rounded-lg border border-gray-200 text-gray-700 transition hover:bg-gray-100 disabled:cursor-not-allowed disabled:opacity-30"
              aria-label="Ponto anterior"
              title="Ponto anterior"
            >
              <ChevronLeft className="size-5" />
            </button>

            {/* Slider */}
            <input
              type="range"
              min={0}
              max={routePoints.length - 1}
              step={1}
              value={pointIndex}
              onChange={(event) =>
                onSelectedPointIndexChange(Number(event.target.value))
              }
              className="h-2 min-w-0 flex-1 cursor-pointer accent-blue-600"
              aria-label="Posição na trajetória"
            />

            {/* Next point */}
            <button
              type="button"
              disabled={pointIndex === routePoints.length - 1}
              onClick={() =>
                onSelectedPointIndexChange(pointIndex + 1)
              }
              className="flex size-9 shrink-0 items-center justify-center rounded-lg border border-gray-200 text-gray-700 transition hover:bg-gray-100 disabled:cursor-not-allowed disabled:opacity-30"
              aria-label="Próximo ponto"
              title="Próximo ponto"
            >
              <ChevronRight className="size-5" />
            </button>
          </div>

          <div className="mt-1 flex justify-between text-[11px] text-gray-400">
            <span>Mais antigo</span>
            <span>Mais recente</span>
          </div>
        </div>
      )}

      {/* Aircraft / airport information */}
      <div className="space-y-2">
        <DetailRow
          label="Latitude"
          value={lat != null
            ? (typeof lat === "number" ? lat.toFixed(2) : lat)
            : "null"}
          icon={<MapPin className="size-6" />}
        />

        <DetailRow
          label="Longitude"
          value={lon != null
            ? (typeof lon === "number" ? lon.toFixed(2) : lon)
            : "null"}
          icon={<MapPin className="size-6" />}
        />

        {isPlane && currentPoint && (
          <>
            <DetailRow
              label="Data e hora"
              value={currentPoint.timestamp != null
                ? formatTimestamp(currentPoint.timestamp)
                : "null"}
              icon={<Clock3 className="size-6" />}
            />

            <DetailRow
              label="Altitude"
              value={currentPoint.altitude != null
                ? `${currentPoint.altitude.toFixed(0)} m`
                : "null"}
              icon={<MapPin className="size-6" />}
            />

            <DetailRow
              label="Speed"
              value={currentPoint.speed != null
                ? `${currentPoint.speed.toFixed(1)} m/s`
                : "null"}
              icon={<MapPin className="size-6" />}
            />

            <DetailRow
              label="Heading"
              value={currentPoint.heading != null
                ? `${currentPoint.heading.toFixed(1)}°`
                : "null"}
              icon={<MapPin className="size-6" />}
            />
          </>
        )}
      </div>
    </aside>
  );
}
