import { useEffect, useState } from "react";
import rawPayload from "../data/analyticsPayload.json";
import type {
  AnalyticsPayload,
  DegradationTrajectoryData,
  ModelBenchmarkEntry,
  QuadrantRiskEntry,
  SpectralCurvesData,
} from "../data/analyticsTypes";

const ANALYTICS_DATA = rawPayload as AnalyticsPayload;

type AnalyticsTab = "models" | "spectrum" | "forecast";

interface AnalyticsModalProps {
  isOpen: boolean;
  onClose: () => void;
}

function ModelStatCard({
  title,
  badge,
  accentColor,
  entry,
}: {
  title: string;
  badge: string;
  accentColor: string;
  entry: ModelBenchmarkEntry;
}) {
  return (
    <div
      style={{
        flex: 1,
        background: "rgba(15, 23, 42, 0.65)",
        border: `1px solid ${accentColor}44`,
        borderRadius: 8,
        padding: "14px 16px",
        display: "flex",
        flexDirection: "column",
        gap: 10,
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <div style={{ fontSize: 10, color: accentColor, fontWeight: 700, letterSpacing: 1 }}>
            {badge}
          </div>
          <div
            style={{
              fontFamily: "Inter, sans-serif",
              fontSize: 15,
              fontWeight: 700,
              color: "#f8fafc",
              marginTop: 2,
            }}
          >
            {title}
          </div>
        </div>
        <span
          style={{
            fontSize: 10,
            padding: "3px 8px",
            borderRadius: 4,
            background: `${accentColor}22`,
            color: accentColor,
            border: `1px solid ${accentColor}55`,
            fontWeight: 700,
          }}
        >
          {(entry.total_parameters / 1000).toFixed(1)}k params
        </span>
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(4, 1fr)",
          gap: 8,
          paddingTop: 6,
          borderTop: "1px solid rgba(148, 163, 184, 0.12)",
        }}
      >
        <div>
          <div style={{ fontSize: 9, color: "#64748b" }}>VAL ACC</div>
          <div style={{ fontSize: 14, fontWeight: 700, color: "#f8fafc" }}>
            {(entry.accuracy * 100).toFixed(2)}%
          </div>
        </div>
        <div>
          <div style={{ fontSize: 9, color: "#64748b" }}>BLIGHT F1</div>
          <div style={{ fontSize: 14, fontWeight: 700, color: accentColor }}>
            {entry.blight_f1.toFixed(4)}
          </div>
        </div>
        <div>
          <div style={{ fontSize: 9, color: "#64748b" }}>RECALL</div>
          <div style={{ fontSize: 14, fontWeight: 700, color: "#34d399" }}>
            {(entry.blight_recall * 100).toFixed(0)}%
          </div>
        </div>
        <div>
          <div style={{ fontSize: 9, color: "#64748b" }}>LATENCY</div>
          <div style={{ fontSize: 14, fontWeight: 700, color: "#cbd5e1" }}>
            {entry.avg_inference_ms_per_sample.toFixed(2)}ms
          </div>
        </div>
      </div>

      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          fontSize: 10,
          color: "#94a3b8",
          paddingTop: 4,
        }}
      >
        <span>Precision: {(entry.blight_precision * 100).toFixed(1)}%</span>
        <span>
          Ckpt: {entry.checkpoint} ({entry.checkpoint_size_kb} KB)
        </span>
      </div>
    </div>
  );
}

function FullSpectrumTab({ spectralCurves }: { spectralCurves: SpectralCurvesData }) {
  const [hoveredBandIdx, setHoveredBandIdx] = useState<number>(14); // Default near Red-Edge (~720nm)

  const minWl = 400;
  const maxWl = 2500;
  const xStart = 44;
  const xEnd = 760;
  const yTop = 20;
  const yBottom = 185;
  const maxRefl = 0.65;

  const wlToX = (wl: number) => xStart + ((wl - minWl) / (maxWl - minWl)) * (xEnd - xStart);
  const reflToY = (r: number) => yBottom - (Math.min(r, maxRefl) / maxRefl) * (yBottom - yTop);

  const buildPolyline = (values: number[]) =>
    spectralCurves.wavelengthsNm
      .map((wl, i) => `${wlToX(wl).toFixed(1)},${reflToY(values[i]).toFixed(1)}`)
      .join(" ");

  const activeIdx = Math.min(hoveredBandIdx, spectralCurves.wavelengthsNm.length - 1);
  const activeWl = spectralCurves.wavelengthsNm[activeIdx];
  const activeHealthy = spectralCurves.healthyMean[activeIdx];
  const activeBlight = spectralCurves.blightMean[activeIdx];
  const activeSoil = spectralCurves.soilMean[activeIdx];
  const activeX = wlToX(activeWl);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Diagnostic Region Highlights */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 10 }}>
        <div
          style={{
            background: "rgba(239, 68, 68, 0.1)",
            border: "1px solid rgba(239, 68, 68, 0.3)",
            borderRadius: 8,
            padding: "10px 12px",
          }}
        >
          <div style={{ fontSize: 9.5, color: "#f87171", fontWeight: 700 }}>
            RED-EDGE INFLECTION (690–760 NM)
          </div>
          <div style={{ fontSize: 16, fontWeight: 700, color: "#fca5a5", marginTop: 2 }}>
            {(spectralCurves.diagnostics.redEdgeMeanShift * 100).toFixed(2)}% Reflectance Shift
          </div>
          <div style={{ fontSize: 10, color: "#94a3b8", marginTop: 2 }}>
            Pre-visual chlorophyll absorption collapse
          </div>
        </div>

        <div
          style={{
            background: "rgba(245, 158, 11, 0.1)",
            border: "1px solid rgba(245, 158, 11, 0.3)",
            borderRadius: 8,
            padding: "10px 12px",
          }}
        >
          <div style={{ fontSize: 9.5, color: "#fbbf24", fontWeight: 700 }}>
            SWIR MOISTURE WINDOW (1550–2200 NM)
          </div>
          <div style={{ fontSize: 16, fontWeight: 700, color: "#fcd34d", marginTop: 2 }}>
            +{(spectralCurves.diagnostics.swirMoistureMeanShift * 100).toFixed(2)}% Stress Rise
          </div>
          <div style={{ fontSize: 10, color: "#94a3b8", marginTop: 2 }}>
            Early foliar desiccation & water trough shift
          </div>
        </div>

        <div
          style={{
            background: "rgba(16, 185, 129, 0.1)",
            border: "1px solid rgba(52, 211, 153, 0.3)",
            borderRadius: 8,
            padding: "10px 12px",
          }}
        >
          <div style={{ fontSize: 9.5, color: "#34d399", fontWeight: 700 }}>
            HYPERSPECTRAL BANDS SAMPLED
          </div>
          <div style={{ fontSize: 16, fontWeight: 700, color: "#6ee7b7", marginTop: 2 }}>
            {spectralCurves.sampledCount} / {spectralCurves.bandCountTotal} Channels
          </div>
          <div style={{ fontSize: 10, color: "#94a3b8", marginTop: 2 }}>
            Continuous radiance mean across Parcel 01
          </div>
        </div>
      </div>

      {/* Interactive 400-2500 nm Curve */}
      <div
        style={{
          background: "rgba(15, 23, 42, 0.6)",
          border: "1px solid rgba(56, 189, 248, 0.25)",
          borderRadius: 8,
          padding: "14px 16px",
        }}
      >
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            marginBottom: 8,
            flexWrap: "wrap",
            gap: 8,
          }}
        >
          <div style={{ fontSize: 10.5, fontWeight: 700, color: "#38bdf8", letterSpacing: 1 }}>
            CONTINUOUS SPECTRAL SIGNATURE (400–2,500 NM) — PARCEL CLASS MEANS
          </div>
          <div style={{ display: "flex", gap: 14, fontSize: 10.5 }}>
            <span style={{ color: "#34d399" }}>━ Healthy Canopy</span>
            <span style={{ color: "#ef4444" }}>━ Pre-Visual Blight (Zone B)</span>
            <span style={{ color: "#94a3b8" }}>╌ Soil / Roads</span>
          </div>
        </div>

        <svg viewBox="0 0 780 215" style={{ width: "100%", height: 215, overflow: "visible" }}>
          {/* Shaded Red-Edge Diagnostic Band (690-760nm) */}
          <rect
            x={wlToX(690)}
            y={yTop}
            width={wlToX(760) - wlToX(690)}
            height={yBottom - yTop}
            fill="rgba(239, 68, 68, 0.13)"
          />
          <text
            x={(wlToX(690) + wlToX(760)) / 2}
            y={yTop + 12}
            fill="#fca5a5"
            fontSize="8.5"
            textAnchor="middle"
          >
            Red-Edge
          </text>

          {/* Shaded SWIR Diagnostic Band (1550-2200nm) */}
          <rect
            x={wlToX(1550)}
            y={yTop}
            width={wlToX(2200) - wlToX(1550)}
            height={yBottom - yTop}
            fill="rgba(245, 158, 11, 0.1)"
          />
          <text
            x={(wlToX(1550) + wlToX(2200)) / 2}
            y={yTop + 12}
            fill="#fcd34d"
            fontSize="8.5"
            textAnchor="middle"
          >
            SWIR Water Absorption Window
          </text>

          {/* Y Grid */}
          {[0.15, 0.3, 0.45, 0.6].map((r) => {
            const y = reflToY(r);
            return (
              <g key={r}>
                <line
                  x1={xStart}
                  y1={y}
                  x2={xEnd}
                  y2={y}
                  stroke="rgba(148, 163, 184, 0.12)"
                  strokeDasharray="3 3"
                />
                <text x={xStart - 6} y={y + 3} fill="#64748b" fontSize="9" textAnchor="end">
                  {Math.round(r * 100)}%
                </text>
              </g>
            );
          })}

          {/* X Axis Ticks */}
          {[400, 700, 1000, 1300, 1600, 1900, 2200, 2500].map((wl) => {
            const x = wlToX(wl);
            return (
              <g key={wl}>
                <line x1={x} y1={yBottom} x2={x} y2={yBottom + 4} stroke="#64748b" />
                <text x={x} y={yBottom + 16} fill="#94a3b8" fontSize="9.5" textAnchor="middle">
                  {wl}nm
                </text>
              </g>
            );
          })}
          <line x1={xStart} y1={yBottom} x2={xEnd} y2={yBottom} stroke="rgba(148, 163, 184, 0.4)" />

          {/* Soil Curve */}
          <polyline
            fill="none"
            stroke="#94a3b8"
            strokeWidth="1.6"
            strokeDasharray="4 3"
            points={buildPolyline(spectralCurves.soilMean)}
          />
          {/* Healthy Curve */}
          <polyline
            fill="none"
            stroke="#10b981"
            strokeWidth="2.4"
            points={buildPolyline(spectralCurves.healthyMean)}
          />
          {/* Blight Curve */}
          <polyline
            fill="none"
            stroke="#ef4444"
            strokeWidth="2.4"
            points={buildPolyline(spectralCurves.blightMean)}
          />

          {/* Active Hover Crosshair */}
          <line
            x1={activeX}
            y1={yTop}
            x2={activeX}
            y2={yBottom}
            stroke="rgba(56, 189, 248, 0.7)"
            strokeDasharray="3 2"
          />
          <circle cx={activeX} cy={reflToY(activeHealthy)} r="4" fill="#10b981" stroke="#fff" />
          <circle cx={activeX} cy={reflToY(activeBlight)} r="4" fill="#ef4444" stroke="#fff" />
          <circle cx={activeX} cy={reflToY(activeSoil)} r="3.5" fill="#94a3b8" stroke="#fff" />

          {/* Invisible Hover Hit Columns */}
          {spectralCurves.wavelengthsNm.map((wl, i) => {
            const cx = wlToX(wl);
            const sliceW = (xEnd - xStart) / spectralCurves.wavelengthsNm.length;
            return (
              <rect
                key={wl}
                x={cx - sliceW / 2}
                y={yTop}
                width={sliceW}
                height={yBottom - yTop}
                fill="transparent"
                style={{ cursor: "crosshair" }}
                onMouseEnter={() => setHoveredBandIdx(i)}
              />
            );
          })}
        </svg>

        {/* Crosshair Readout */}
        <div
          style={{
            marginTop: 8,
            padding: "8px 12px",
            borderRadius: 6,
            background: "rgba(10, 15, 26, 0.75)",
            border: "1px solid rgba(148, 163, 184, 0.14)",
            display: "flex",
            justifyContent: "space-between",
            flexWrap: "wrap",
            gap: 12,
            fontSize: 11,
          }}
        >
          <span>
            WAVELENGTH: <strong style={{ color: "#38bdf8" }}>{activeWl.toFixed(1)} nm</strong>
          </span>
          <span>
            Healthy: <strong style={{ color: "#34d399" }}>{(activeHealthy * 100).toFixed(2)}%</strong>
          </span>
          <span>
            Blight: <strong style={{ color: "#f87171" }}>{(activeBlight * 100).toFixed(2)}%</strong>
          </span>
          <span>
            Soil: <strong style={{ color: "#cbd5e1" }}>{(activeSoil * 100).toFixed(2)}%</strong>
          </span>
          <span>
            Delta (Blight - Healthy):{" "}
            <strong
              style={{
                color: activeBlight - activeHealthy < 0 ? "#f87171" : "#fbbf24",
              }}
            >
              {activeBlight - activeHealthy >= 0 ? "+" : ""}
              {((activeBlight - activeHealthy) * 100).toFixed(2)}%
            </strong>
          </span>
        </div>
      </div>
    </div>
  );
}

function QuadrantAndForecastTab({
  quadrants,
  trajectory,
}: {
  quadrants: QuadrantRiskEntry[];
  trajectory: DegradationTrajectoryData;
}) {
  const [hoveredDayIdx, setHoveredDayIdx] = useState<number>(trajectory.points.length - 1);

  const pts = trajectory.points;
  const xStart = 44;
  const xEnd = 760;
  const yTop = 22;
  const yBottom = 178;

  const idxToX = (i: number) => xStart + (i / Math.max(pts.length - 1, 1)) * (xEnd - xStart);
  const valToY = (v: number) => yBottom - ((v - 0.25) / 0.7) * (yBottom - yTop);

  const buildPath = (selector: (p: (typeof pts)[number]) => number) =>
    pts.map((p, i) => `${idxToX(i).toFixed(1)},${valToY(selector(p)).toFixed(1)}`).join(" ");

  const rgbVisibleStartIdx = pts.findIndex((p) => p.dayOffset === trajectory.rgbVisibleStartOffset);
  const activePoint = pts[Math.min(hoveredDayIdx, pts.length - 1)];
  const activeX = idxToX(Math.min(hoveredDayIdx, pts.length - 1));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Quadrant Acreage Risk Breakdown */}
      <div>
        <div
          style={{
            fontSize: 10.5,
            fontWeight: 700,
            color: "#34d399",
            letterSpacing: 1,
            marginBottom: 8,
          }}
        >
          QUADRANT ACREAGE RISK BREAKDOWN (ZONES A–D)
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(2, 1fr)", gap: 10 }}>
          {quadrants.map((q) => {
            const isCritical = q.status === "critical";
            return (
              <div
                key={q.id}
                style={{
                  background: "rgba(15, 23, 42, 0.65)",
                  border: isCritical
                    ? "1px solid rgba(239, 68, 68, 0.45)"
                    : "1px solid rgba(148, 163, 184, 0.16)",
                  borderRadius: 8,
                  padding: "10px 12px",
                  display: "flex",
                  flexDirection: "column",
                  gap: 6,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <div>
                    <strong style={{ color: "#f8fafc", fontSize: 12.5 }}>{q.code}</strong>{" "}
                    <span style={{ color: "#94a3b8", fontSize: 11 }}>· {q.crop}</span>
                  </div>
                  <span
                    style={{
                      fontSize: 9.5,
                      fontWeight: 700,
                      padding: "2px 6px",
                      borderRadius: 4,
                      background: isCritical
                        ? "rgba(239, 68, 68, 0.22)"
                        : "rgba(16, 185, 129, 0.18)",
                      color: isCritical ? "#f87171" : "#34d399",
                    }}
                  >
                    {isCritical ? `${q.atRiskAcres} ac AT RISK (${q.riskPercent}%)` : "0.00 ac NOMINAL"}
                  </span>
                </div>

                {/* Proportional Bar */}
                <div
                  style={{
                    height: 6,
                    borderRadius: 3,
                    background: "rgba(16, 185, 129, 0.35)",
                    overflow: "hidden",
                    display: "flex",
                  }}
                >
                  {q.atRiskAcres > 0 && (
                    <div
                      style={{
                        width: `${Math.max(q.riskPercent * 5, 4)}%`,
                        background: "#ef4444",
                      }}
                    />
                  )}
                </div>

                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    fontSize: 10,
                    color: "#94a3b8",
                  }}
                >
                  <span>Variety: {q.variety}</span>
                  <span>Healthy: {q.healthyAcres} / {q.totalAcres} ac</span>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* 21-Day Foliar Degradation Trajectory */}
      <div
        style={{
          background: "rgba(15, 23, 42, 0.6)",
          border: "1px solid rgba(245, 158, 11, 0.3)",
          borderRadius: 8,
          padding: "14px 16px",
        }}
      >
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            marginBottom: 8,
            flexWrap: "wrap",
            gap: 8,
          }}
        >
          <div>
            <div style={{ fontSize: 10.5, fontWeight: 700, color: "#fbbf24", letterSpacing: 1 }}>
              21-DAY PRE-VISUAL FOLIAR DEGRADATION FORECAST (CHLOROPHYLL VIGOR INDEX)
            </div>
            <div style={{ fontSize: 10, color: "#94a3b8", marginTop: 2 }}>
              Hover days to compare untreated Zone B collapse vs. early precision spot-treatment.
            </div>
          </div>
          <div style={{ display: "flex", gap: 12, fontSize: 10 }}>
            <span style={{ color: "#34d399" }}>━ Healthy Reference</span>
            <span style={{ color: "#38bdf8" }}>━ Spot-Treated (D-19)</span>
            <span style={{ color: "#ef4444" }}>━ Untreated Collapse</span>
          </div>
        </div>

        <svg viewBox="0 0 780 205" style={{ width: "100%", height: 205, overflow: "visible" }}>
          {/* RGB Visibility Zone (D-5 -> D0) */}
          {rgbVisibleStartIdx >= 0 && (
            <>
              <rect
                x={idxToX(rgbVisibleStartIdx)}
                y={yTop}
                width={xEnd - idxToX(rgbVisibleStartIdx)}
                height={yBottom - yTop}
                fill="rgba(239, 68, 68, 0.14)"
              />
              <text
                x={(idxToX(rgbVisibleStartIdx) + xEnd) / 2}
                y={yTop + 12}
                fill="#fca5a5"
                fontSize="8.5"
                textAnchor="middle"
              >
                Visible RGB Symptoms (Too Late)
              </text>
            </>
          )}

          {/* Y Grid */}
          {[0.3, 0.5, 0.7, 0.9].map((val) => {
            const y = valToY(val);
            return (
              <g key={val}>
                <line
                  x1={xStart}
                  y1={y}
                  x2={xEnd}
                  y2={y}
                  stroke="rgba(148, 163, 184, 0.12)"
                  strokeDasharray="3 3"
                />
                <text x={xStart - 6} y={y + 3} fill="#64748b" fontSize="9" textAnchor="end">
                  {val.toFixed(1)}
                </text>
              </g>
            );
          })}
          <line x1={xStart} y1={yBottom} x2={xEnd} y2={yBottom} stroke="rgba(148, 163, 184, 0.35)" />

          {/* X Axis Day Labels (every 3 days) */}
          {pts.map((p, i) => {
            if (i % 3 !== 0 && i !== pts.length - 1) return null;
            const x = idxToX(i);
            return (
              <text key={p.label} x={x} y={yBottom + 15} fill="#94a3b8" fontSize="9" textAnchor="middle">
                {p.label}
              </text>
            );
          })}

          <polyline
            fill="none"
            stroke="#10b981"
            strokeWidth="2"
            strokeDasharray="4 2"
            points={buildPath((p) => p.healthyChlorophyllIndex)}
          />
          <polyline
            fill="none"
            stroke="#38bdf8"
            strokeWidth="2.4"
            points={buildPath((p) => p.spotTreatedHotspotIndex)}
          />
          <polyline
            fill="none"
            stroke="#ef4444"
            strokeWidth="2.6"
            points={buildPath((p) => p.untreatedHotspotIndex)}
          />

          {/* Crosshair */}
          <line
            x1={activeX}
            y1={yTop}
            x2={activeX}
            y2={yBottom}
            stroke="rgba(251, 191, 36, 0.7)"
            strokeDasharray="3 2"
          />
          <circle
            cx={activeX}
            cy={valToY(activePoint.spotTreatedHotspotIndex)}
            r="4"
            fill="#38bdf8"
            stroke="#fff"
          />
          <circle
            cx={activeX}
            cy={valToY(activePoint.untreatedHotspotIndex)}
            r="4"
            fill="#ef4444"
            stroke="#fff"
          />

          {pts.map((p, i) => {
            const cx = idxToX(i);
            const sliceW = (xEnd - xStart) / pts.length;
            return (
              <rect
                key={p.label}
                x={cx - sliceW / 2}
                y={yTop}
                width={sliceW}
                height={yBottom - yTop}
                fill="transparent"
                style={{ cursor: "crosshair" }}
                onMouseEnter={() => setHoveredDayIdx(i)}
              />
            );
          })}
        </svg>

        {/* Trajectory Readout Strip */}
        <div
          style={{
            marginTop: 8,
            padding: "8px 12px",
            borderRadius: 6,
            background: "rgba(10, 15, 26, 0.75)",
            border: "1px solid rgba(148, 163, 184, 0.14)",
            display: "flex",
            justifyContent: "space-between",
            flexWrap: "wrap",
            gap: 10,
            fontSize: 11,
          }}
        >
          <span>
            TIMELINE: <strong style={{ color: "#fbbf24" }}>{activePoint.label}</strong>
          </span>
          <span>
            Spot-Treated Vigor:{" "}
            <strong style={{ color: "#38bdf8" }}>
              {activePoint.spotTreatedHotspotIndex.toFixed(2)} ({activePoint.spotTreatedAffectedAcres} ac)
            </strong>
          </span>
          <span>
            Untreated Vigor:{" "}
            <strong style={{ color: "#f87171" }}>
              {activePoint.untreatedHotspotIndex.toFixed(2)} ({activePoint.untreatedAffectedAcres} ac spread)
            </strong>
          </span>
          <span>
            Day-0 Containment Saved:{" "}
            <strong style={{ color: "#34d399" }}>
              {(trajectory.projectedUntreatedDay0Acres - trajectory.projectedTreatedDay0Acres).toFixed(1)} ac spared
            </strong>
          </span>
        </div>
      </div>
    </div>
  );
}

export function AnalyticsModal({ isOpen, onClose }: AnalyticsModalProps) {
  const [activeTab, setActiveTab] = useState<AnalyticsTab>("models");
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const {
    parcelSummary,
    modelBenchmark,
    vitSpectralAttention,
    quadrantRisk,
    spectralCurves,
    degradationTrajectory,
  } = ANALYTICS_DATA;

  const maxAttn = Math.max(
    ...vitSpectralAttention.healthy_attention_weights,
    ...vitSpectralAttention.blight_attention_weights,
    0.16
  );

  const inspectedIdx = hoveredIdx ?? 0;
  const inspectedLabel = vitSpectralAttention.component_labels[inspectedIdx];
  const inspectedHealthy = vitSpectralAttention.healthy_attention_weights[inspectedIdx];
  const inspectedBlight = vitSpectralAttention.blight_attention_weights[inspectedIdx];
  const inspectedShift = vitSpectralAttention.blight_minus_healthy_shift[inspectedIdx];

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(5, 8, 15, 0.72)",
        backdropFilter: "blur(6px)",
        zIndex: 50,
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: 24,
      }}
      onClick={onClose}
    >
      <div
        className="tactical-panel font-mono reticle-corner"
        style={{
          width: "min(980px, 95vw)",
          maxHeight: "90vh",
          borderRadius: 12,
          padding: "20px 24px",
          overflowY: "auto",
          display: "flex",
          flexDirection: "column",
          gap: 16,
          border: "1px solid rgba(56, 189, 248, 0.35)",
        }}
        onClick={(e) => e.stopPropagation()}
      >
        {/* Modal Header */}
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            borderBottom: "1px solid rgba(148, 163, 184, 0.15)",
            paddingBottom: 12,
            gap: 12,
            flexWrap: "wrap",
          }}
        >
          <div>
            <div style={{ fontSize: 10.5, color: "#38bdf8", fontWeight: 700, letterSpacing: 1.3 }}>
              WEEK 3 TELEMETRY ANALYTICS // NEURAL & SPECTRAL INTELLIGENCE
            </div>
            <div
              style={{
                fontFamily: "Inter, sans-serif",
                fontSize: 18,
                fontWeight: 700,
                color: "#f8fafc",
                marginTop: 2,
              }}
            >
              {parcelSummary.name} — Multi-Dimensional Diagnostics
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            style={{
              background: "rgba(15, 23, 42, 0.7)",
              border: "1px solid rgba(148, 163, 184, 0.25)",
              color: "#cbd5e1",
              borderRadius: 6,
              padding: "6px 12px",
              fontSize: 11,
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            ✕ CLOSE [ESC]
          </button>
        </div>

        {/* Navigation Tabs */}
        <div
          style={{
            display: "flex",
            gap: 8,
            background: "rgba(15, 23, 42, 0.6)",
            padding: 4,
            borderRadius: 8,
            border: "1px solid rgba(148, 163, 184, 0.14)",
          }}
        >
          {[
            { id: "models", label: "🧠 MODELS & VIT ATTENTION" },
            { id: "spectrum", label: "🌈 400–2500 NM SPECTRUM" },
            { id: "forecast", label: "📈 QUADRANT RISK & 21-DAY FORECAST" },
          ].map((tab) => {
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id as AnalyticsTab)}
                style={{
                  flex: 1,
                  padding: "8px 12px",
                  borderRadius: 6,
                  border: active
                    ? "1px solid rgba(56, 189, 248, 0.55)"
                    : "1px solid transparent",
                  background: active ? "rgba(56, 189, 248, 0.18)" : "transparent",
                  color: active ? "#38bdf8" : "#94a3b8",
                  fontSize: 11,
                  fontWeight: 700,
                  cursor: "pointer",
                  transition: "all 0.15s ease",
                }}
              >
                {tab.label}
              </button>
            );
          })}
        </div>

        {/* Tab 1: Model Benchmark & ViT Spectral Attention */}
        {activeTab === "models" && (
          <>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 10 }}>
              {[
                {
                  label: "PARCEL EXTENT",
                  value: `${parcelSummary.totalAcres} ac`,
                  sub: "201 × 201 px @ 10m GSD",
                  color: "#e2e8f0",
                },
                {
                  label: "DETECTED BLIGHT RISK",
                  value: `${parcelSummary.atRiskAcres} ac`,
                  sub: "Zone B Pre-Visual Hotspot",
                  color: "#f87171",
                },
                {
                  label: "EARLY WARNING LEAD",
                  value: `${parcelSummary.earlyWarningDays} Days`,
                  sub: "Prior to visual chlorosis",
                  color: "#fbbf24",
                },
                {
                  label: "VIT ATTENTION FOCUS",
                  value: vitSpectralAttention.top_blight_components
                    .slice(0, 2)
                    .map((t) => t.component)
                    .join(" + "),
                  sub: `+${(vitSpectralAttention.top_blight_components[0]?.shift_vs_healthy * 100).toFixed(1)}% blight shift`,
                  color: "#a78bfa",
                },
              ].map((kpi) => (
                <div
                  key={kpi.label}
                  style={{
                    background: "rgba(15, 23, 42, 0.55)",
                    border: "1px solid rgba(148, 163, 184, 0.14)",
                    borderRadius: 8,
                    padding: "10px 12px",
                  }}
                >
                  <div style={{ fontSize: 9.5, color: "#64748b", letterSpacing: 0.8 }}>
                    {kpi.label}
                  </div>
                  <div style={{ fontSize: 17, fontWeight: 700, color: kpi.color, marginTop: 2 }}>
                    {kpi.value}
                  </div>
                  <div style={{ fontSize: 10, color: "#94a3b8", marginTop: 2 }}>{kpi.sub}</div>
                </div>
              ))}
            </div>

            <div>
              <div
                style={{
                  fontSize: 10.5,
                  fontWeight: 700,
                  color: "#34d399",
                  letterSpacing: 1,
                  marginBottom: 8,
                }}
              >
                ARCHITECTURE BENCHMARK — IDENTICAL STRATIFIED VALIDATION SPLIT
              </div>
              <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
                <ModelStatCard
                  title="SpatialSpectral3DCNN"
                  badge="WEEK 2 BASELINE"
                  accentColor="#34d399"
                  entry={modelBenchmark["3dcnn"]}
                />
                <ModelStatCard
                  title="Hybrid3DCNNViT"
                  badge="WEEK 3 TRANSFORMER"
                  accentColor="#a78bfa"
                  entry={modelBenchmark.vit_hybrid}
                />
              </div>
            </div>

            <div
              style={{
                background: "rgba(15, 23, 42, 0.55)",
                border: "1px solid rgba(167, 139, 250, 0.25)",
                borderRadius: 8,
                padding: "14px 16px",
              }}
            >
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  marginBottom: 10,
                  flexWrap: "wrap",
                  gap: 8,
                }}
              >
                <div>
                  <div style={{ fontSize: 10.5, fontWeight: 700, color: "#a78bfa", letterSpacing: 1 }}>
                    VIT [CLS] SPECTRAL SELF-ATTENTION PROFILE (PC1–PC16)
                  </div>
                  <div style={{ fontSize: 10.5, color: "#94a3b8", marginTop: 2 }}>
                    Hover bars to compare transformer attention weights on Healthy vs. Pre-Visual Blight patches.
                  </div>
                </div>

                <div style={{ display: "flex", alignItems: "center", gap: 12, fontSize: 10.5 }}>
                  <span style={{ color: "#34d399" }}>■ Healthy Canopy</span>
                  <span style={{ color: "#f87171" }}>■ Pre-Visual Blight</span>
                </div>
              </div>

              <svg viewBox="0 0 780 185" style={{ width: "100%", height: 185, overflow: "visible" }}>
                {[0.25, 0.5, 0.75, 1.0].map((frac) => {
                  const y = 150 - frac * 125;
                  const pctLabel = `${(frac * maxAttn * 100).toFixed(0)}%`;
                  return (
                    <g key={frac}>
                      <line
                        x1="36"
                        y1={y}
                        x2="768"
                        y2={y}
                        stroke="rgba(148, 163, 184, 0.12)"
                        strokeDasharray="3 3"
                      />
                      <text x="30" y={y + 3} fill="#64748b" fontSize="9" textAnchor="end">
                        {pctLabel}
                      </text>
                    </g>
                  );
                })}
                <line x1="36" y1="150" x2="768" y2="150" stroke="rgba(148, 163, 184, 0.35)" />

                {vitSpectralAttention.component_labels.map((label, idx) => {
                  const groupWidth = 45.5;
                  const x0 = 42 + idx * groupWidth;
                  const hWeight = vitSpectralAttention.healthy_attention_weights[idx];
                  const bWeight = vitSpectralAttention.blight_attention_weights[idx];
                  const hHeight = (hWeight / maxAttn) * 125;
                  const bHeight = (bWeight / maxAttn) * 125;
                  const isHighlighted = inspectedIdx === idx;

                  return (
                    <g
                      key={label}
                      style={{ cursor: "pointer" }}
                      onMouseEnter={() => setHoveredIdx(idx)}
                    >
                      {isHighlighted && (
                        <rect
                          x={x0 - 3}
                          y={18}
                          width={38}
                          height={134}
                          rx={4}
                          fill="rgba(167, 139, 250, 0.12)"
                        />
                      )}
                      <rect
                        x={x0}
                        y={150 - hHeight}
                        width={14}
                        height={hHeight}
                        rx={2}
                        fill="#10b981"
                        opacity={isHighlighted ? 1 : 0.78}
                      />
                      <rect
                        x={x0 + 16}
                        y={150 - bHeight}
                        width={14}
                        height={bHeight}
                        rx={2}
                        fill="#ef4444"
                        opacity={isHighlighted ? 1 : 0.85}
                      />
                      <text
                        x={x0 + 15}
                        y={166}
                        fill={isHighlighted ? "#f8fafc" : "#94a3b8"}
                        fontSize="9.5"
                        fontWeight={isHighlighted ? 700 : 400}
                        textAnchor="middle"
                      >
                        {label}
                      </text>
                    </g>
                  );
                })}
              </svg>

              <div
                style={{
                  marginTop: 8,
                  padding: "8px 12px",
                  borderRadius: 6,
                  background: "rgba(10, 15, 26, 0.7)",
                  border: "1px solid rgba(148, 163, 184, 0.12)",
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  flexWrap: "wrap",
                  gap: 10,
                  fontSize: 11,
                }}
              >
                <div>
                  INSPECTING: <strong style={{ color: "#a78bfa" }}>{inspectedLabel}</strong>
                </div>
                <div>
                  Healthy Attention:{" "}
                  <strong style={{ color: "#34d399" }}>
                    {(inspectedHealthy * 100).toFixed(2)}%
                  </strong>
                </div>
                <div>
                  Blight Attention:{" "}
                  <strong style={{ color: "#f87171" }}>
                    {(inspectedBlight * 100).toFixed(2)}%
                  </strong>
                </div>
                <div>
                  Pathogen Shift:{" "}
                  <strong style={{ color: inspectedShift >= 0 ? "#fbbf24" : "#94a3b8" }}>
                    {inspectedShift >= 0 ? "+" : ""}
                    {(inspectedShift * 100).toFixed(2)}%
                  </strong>
                </div>
              </div>
            </div>
          </>
        )}

        {/* Tab 2: Full 400-2500nm Spectral Curves */}
        {activeTab === "spectrum" && <FullSpectrumTab spectralCurves={spectralCurves} />}

        {/* Tab 3: Quadrant Acreage Breakdown & 21-Day Degradation Forecast */}
        {activeTab === "forecast" && (
          <QuadrantAndForecastTab
            quadrants={quadrantRisk}
            trajectory={degradationTrajectory}
          />
        )}
      </div>
    </div>
  );
}
