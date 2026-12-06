import rawTemporalSnapshots from "../data/temporalSnapshots.json";
import { MOCK_HEATMAP_PREDICTIONS, type HeatmapGridCell } from "../data/mockHeatmap";

export type DayOffset = -21 | -14 | -7 | -3 | 0;
export type TemporalScenario = "untreated" | "spot_treated";
export type ModelType = "vit_hybrid" | "3dcnn";

export interface TemporalPassMeta {
  dayOffset: DayOffset;
  label: string;
  captureDate: string;
  timestamp: string;
  stage: string;
  rgbVisible: boolean;
}

export interface TemporalHeatmapResult {
  parcelId: string;
  modelType: string;
  modelArchitecture: string;
  timestamp: string;
  dayOffset: DayOffset;
  dayLabel: string;
  scenario: TemporalScenario;
  stage: string;
  rgbVisible: boolean;
  atRiskAcreage: number;
  criticalHotspotsCount: number;
  maxBlightProbability: number;
  meanZoneBStress: number;
  cells: HeatmapGridCell[];
  source: "live_api" | "offline_snapshot";
}

export interface PixelInspectResult {
  row: number;
  col: number;
  zone: string;
  modelType: string;
  modelArchitecture: string;
  predictedClass: 0 | 1 | 2;
  riskLevel: string;
  probabilities: {
    soil: number;
    healthy: number;
    blight: number;
  };
  spectralAttention: number[] | null;
  spectrum: { wavelengthNm: number; reflectance: number }[];
}

interface TemporalSnapshotBundle {
  passes: TemporalPassMeta[];
  scenarios: Record<
    TemporalScenario,
    Record<
      string,
      Omit<TemporalHeatmapResult, "source">
    >
  >;
}

const TEMPORAL_BUNDLE = rawTemporalSnapshots as unknown as TemporalSnapshotBundle;
export const TEMPORAL_PASSES: TemporalPassMeta[] = TEMPORAL_BUNDLE.passes;

export const API_BASE_URL =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.trim() ||
  "http://localhost:8000";

async function fetchWithTimeout(url: string, timeoutMs: number = 1500): Promise<Response> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { signal: controller.signal });
  } finally {
    window.clearTimeout(timer);
  }
}

export async function checkApiHealth(): Promise<boolean> {
  try {
    const resp = await fetchWithTimeout(`${API_BASE_URL}/health`, 1200);
    if (!resp.ok) return false;
    const data = (await resp.json()) as { status?: string };
    return data.status === "ok";
  } catch {
    return false;
  }
}

function getOfflineTemporalHeatmap(
  dayOffset: DayOffset,
  scenario: TemporalScenario
): TemporalHeatmapResult {
  const snapshot = TEMPORAL_BUNDLE.scenarios[scenario][String(dayOffset)];
  const activeById = new Map<string, HeatmapGridCell>();
  for (const cell of snapshot.cells) {
    activeById.set(cell.id, cell);
  }

  // Merge elevated snapshot cells over nominal parcel background so threshold=0% remains dense
  const mergedCells: HeatmapGridCell[] = MOCK_HEATMAP_PREDICTIONS.cells.map((baseCell) => {
    const updated = activeById.get(baseCell.id);
    if (updated) return updated;
    if (baseCell.predictedClass === 0) return baseCell;
    return {
      ...baseCell,
      blightProbability: 0.04,
      stressScore: 0.08,
      predictedClass: 1,
      riskLevel: "healthy",
    };
  });

  return {
    ...snapshot,
    cells: mergedCells,
    source: "offline_snapshot",
  };
}

export async function fetchTemporalHeatmap(
  dayOffset: DayOffset,
  scenario: TemporalScenario,
  modelType: ModelType,
  preferLiveApi: boolean
): Promise<TemporalHeatmapResult> {
  if (preferLiveApi) {
    try {
      const url = `${API_BASE_URL}/api/v1/temporal/heatmap?day_offset=${dayOffset}&scenario=${scenario}&model_type=${modelType}&step=4`;
      const resp = await fetchWithTimeout(url, 3000);
      if (resp.ok) {
        const data = (await resp.json()) as Omit<TemporalHeatmapResult, "source">;
        return { ...data, source: "live_api" };
      }
    } catch {
      // Fall back smoothly to offline precomputed snapshot
    }
  }
  return getOfflineTemporalHeatmap(dayOffset, scenario);
}

export async function inspectPixelLive(
  row: number,
  col: number,
  modelType: ModelType
): Promise<PixelInspectResult | null> {
  try {
    const url = `${API_BASE_URL}/api/v1/inspect?row=${row}&col=${col}&model_type=${modelType}`;
    const resp = await fetchWithTimeout(url, 1800);
    if (!resp.ok) return null;
    return (await resp.json()) as PixelInspectResult;
  } catch {
    return null;
  }
}
