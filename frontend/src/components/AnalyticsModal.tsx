import { useEffect, useState } from "react";
import rawPayload from "../data/analyticsPayload.json";
import type { AnalyticsPayload, ModelBenchmarkEntry } from "../data/analyticsTypes";

const ANALYTICS_DATA = rawPayload as AnalyticsPayload;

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

      {/* Primary KPI Grid */}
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

      {/* Metadata footer */}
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

export function AnalyticsModal({ isOpen, onClose }: AnalyticsModalProps) {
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

  const { parcelSummary, modelBenchmark, vitSpectralAttention } = ANALYTICS_DATA;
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
          width: "min(960px, 95vw)",
          maxHeight: "88vh",
          borderRadius: 12,
          padding: "20px 24px",
          overflowY: "auto",
          display: "flex",
          flexDirection: "column",
          gap: 18,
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
          }}
        >
          <div>
            <div style={{ fontSize: 10.5, color: "#38bdf8", fontWeight: 700, letterSpacing: 1.3 }}>
              WEEK 3 TELEMETRY ANALYTICS // MODEL BENCHMARK & SPECTRAL ATTENTION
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
              {parcelSummary.name} — Neural & Spectral Diagnostics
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

        {/* Summary KPI Strip */}
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(4, 1fr)",
            gap: 10,
          }}
        >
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

        {/* Side-by-Side Architecture Comparison */}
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

        {/* ViT Spectral Attention Distribution (PC1..PC16) */}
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

          {/* Interactive SVG Grouped Bar Chart */}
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

          {/* Inspected PC Readout Strip */}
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
      </div>
    </div>
  );
}
