import {
  TEMPORAL_PASSES,
  type DayOffset,
  type ModelType,
  type TemporalScenario,
} from "../api/client";

interface TemporalScrubberProps {
  dayOffset: DayOffset;
  onDayChange: (day: DayOffset) => void;
  scenario: TemporalScenario;
  onScenarioChange: (scenario: TemporalScenario) => void;
  isPlaying: boolean;
  onTogglePlay: () => void;
  modelType: ModelType;
  onModelTypeChange: (model: ModelType) => void;
  atRiskAcreage: number;
  apiOnline: boolean;
  isLeftPanelOpen: boolean;
  isRightPanelOpen: boolean;
}

export function TemporalScrubber({
  dayOffset,
  onDayChange,
  scenario,
  onScenarioChange,
  isPlaying,
  onTogglePlay,
  modelType,
  onModelTypeChange,
  atRiskAcreage,
  apiOnline,
  isLeftPanelOpen,
  isRightPanelOpen,
}: TemporalScrubberProps) {
  const currentPass =
    TEMPORAL_PASSES.find((p) => p.dayOffset === dayOffset) ?? TEMPORAL_PASSES[0];

  return (
    <section
      className="tactical-panel font-mono"
      style={{
        position: "absolute",
        bottom: 56,
        left: isLeftPanelOpen ? 374 : 12,
        right: isRightPanelOpen ? 404 : 12,
        borderRadius: 10,
        padding: "10px 14px",
        zIndex: 18,
        display: "flex",
        flexDirection: "column",
        gap: 9,
        transition: "left 0.2s ease, right 0.2s ease",
      }}
    >
      {/* Top Controls Row */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 10,
          flexWrap: "wrap",
        }}
      >
        {/* Play/Pause + Stage Pill */}
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <button
            type="button"
            onClick={onTogglePlay}
            style={{
              display: "flex",
              alignItems: "center",
              gap: 5,
              padding: "4px 10px",
              borderRadius: 6,
              border: isPlaying
                ? "1px solid rgba(56, 189, 248, 0.7)"
                : "1px solid rgba(52, 211, 153, 0.45)",
              background: isPlaying
                ? "rgba(56, 189, 248, 0.22)"
                : "rgba(16, 185, 129, 0.16)",
              color: isPlaying ? "#38bdf8" : "#34d399",
              fontSize: 10.5,
              fontWeight: 700,
              cursor: "pointer",
            }}
          >
            <span>{isPlaying ? "⏸" : "▶"}</span>
            <span>{isPlaying ? "PAUSE" : "PLAY 21D"}</span>
          </button>

          <span
            style={{
              fontSize: 10,
              padding: "3px 8px",
              borderRadius: 4,
              background: currentPass.rgbVisible
                ? "rgba(239, 68, 68, 0.2)"
                : "rgba(16, 185, 129, 0.18)",
              border: currentPass.rgbVisible
                ? "1px solid rgba(239, 68, 68, 0.45)"
                : "1px solid rgba(52, 211, 153, 0.4)",
              color: currentPass.rgbVisible ? "#fca5a5" : "#6ee7b7",
              fontWeight: 700,
            }}
          >
            {currentPass.rgbVisible ? "🔴 RGB VISIBLE" : "🟢 PRE-VISUAL ONLY"} ·{" "}
            {atRiskAcreage} ac
          </span>
        </div>

        {/* Scenario Toggle + Model Switcher */}
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <div
            style={{
              display: "flex",
              background: "rgba(15, 23, 42, 0.65)",
              padding: 2,
              borderRadius: 6,
              border: "1px solid rgba(148, 163, 184, 0.16)",
              gap: 2,
            }}
          >
            <button
              type="button"
              onClick={() => onScenarioChange("untreated")}
              style={{
                padding: "3px 8px",
                borderRadius: 4,
                border: "none",
                cursor: "pointer",
                fontSize: 10,
                fontWeight: 700,
                background:
                  scenario === "untreated" ? "rgba(239, 68, 68, 0.25)" : "transparent",
                color: scenario === "untreated" ? "#fca5a5" : "#64748b",
              }}
            >
              🦠 UNTREATED
            </button>
            <button
              type="button"
              onClick={() => onScenarioChange("spot_treated")}
              style={{
                padding: "3px 8px",
                borderRadius: 4,
                border: "none",
                cursor: "pointer",
                fontSize: 10,
                fontWeight: 700,
                background:
                  scenario === "spot_treated" ? "rgba(56, 189, 248, 0.25)" : "transparent",
                color: scenario === "spot_treated" ? "#7dd3fc" : "#64748b",
              }}
            >
              🚜 SPOT-TREATED (D-19)
            </button>
          </div>

          {apiOnline && (
            <div
              style={{
                display: "flex",
                background: "rgba(15, 23, 42, 0.65)",
                padding: 2,
                borderRadius: 6,
                border: "1px solid rgba(167, 139, 250, 0.25)",
                gap: 2,
              }}
            >
              {(["vit_hybrid", "3dcnn"] as const).map((m) => {
                const active = modelType === m;
                return (
                  <button
                    key={m}
                    type="button"
                    onClick={() => onModelTypeChange(m)}
                    style={{
                      padding: "3px 7px",
                      borderRadius: 4,
                      border: "none",
                      cursor: "pointer",
                      fontSize: 9.5,
                      fontWeight: 700,
                      background: active ? "rgba(167, 139, 250, 0.25)" : "transparent",
                      color: active ? "#ddd6fe" : "#64748b",
                    }}
                  >
                    {m === "vit_hybrid" ? "ViT HYBRID" : "3D-CNN"}
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* 5-Pass Timeline Scrubber Track */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(5, 1fr)",
          gap: 6,
        }}
      >
        {TEMPORAL_PASSES.map((pass) => {
          const isSelected = pass.dayOffset === dayOffset;
          const borderColor = isSelected
            ? pass.rgbVisible
              ? "rgba(239, 68, 68, 0.75)"
              : "rgba(52, 211, 153, 0.75)"
            : "rgba(148, 163, 184, 0.14)";
          const bgColor = isSelected
            ? pass.rgbVisible
              ? "rgba(239, 68, 68, 0.18)"
              : "rgba(16, 185, 129, 0.18)"
            : "rgba(15, 23, 42, 0.55)";

          return (
            <button
              key={pass.dayOffset}
              type="button"
              onClick={() => onDayChange(pass.dayOffset)}
              style={{
                padding: "5px 6px",
                borderRadius: 6,
                border: `1px solid ${borderColor}`,
                background: bgColor,
                cursor: "pointer",
                textAlign: "left",
                display: "flex",
                flexDirection: "column",
                gap: 1,
                transition: "all 0.15s ease",
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span
                  style={{
                    fontSize: 11,
                    fontWeight: 800,
                    color: isSelected ? "#f8fafc" : "#94a3b8",
                  }}
                >
                  {pass.label}
                </span>
                <span style={{ fontSize: 9, color: "#64748b" }}>
                  {pass.captureDate.slice(5)}
                </span>
              </div>
              <div
                style={{
                  fontSize: 8.5,
                  color: isSelected ? "#cbd5e1" : "#64748b",
                  whiteSpace: "nowrap",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                }}
              >
                {pass.stage}
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
}
