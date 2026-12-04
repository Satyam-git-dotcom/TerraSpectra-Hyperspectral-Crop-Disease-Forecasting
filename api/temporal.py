"""Multi-pass temporal crop disease progression engine for Week 4 playback."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from src.config import FARM_SPEC, REPO_ROOT

from api.tiling import SQ_METERS_PER_ACRE, _classify_risk_level

HOTSPOT_CENTER_ROW = 62
HOTSPOT_CENTER_COL = 138

SUPPORTED_SCENARIOS = ("untreated", "spot_treated")

TEMPORAL_PASSES: tuple[dict[str, Any], ...] = (
    {
        "dayOffset": -21,
        "label": "D-21",
        "captureDate": "2026-11-03",
        "timestamp": "2026-11-03T18:30:00Z",
        "stage": "Pre-Visual Onset (AI Early Warning)",
        "rgbVisible": False,
    },
    {
        "dayOffset": -14,
        "label": "D-14",
        "captureDate": "2026-11-10",
        "timestamp": "2026-11-10T18:30:00Z",
        "stage": "Sub-Surface Mesophyll Diffusion",
        "rgbVisible": False,
    },
    {
        "dayOffset": -7,
        "label": "D-7",
        "captureDate": "2026-11-17",
        "timestamp": "2026-11-17T18:30:00Z",
        "stage": "Chlorophyll Absorption Breakdown",
        "rgbVisible": False,
    },
    {
        "dayOffset": -3,
        "label": "D-3",
        "captureDate": "2026-11-21",
        "timestamp": "2026-11-21T18:30:00Z",
        "stage": "Early RGB Chlorosis Threshold",
        "rgbVisible": True,
    },
    {
        "dayOffset": 0,
        "label": "D0",
        "captureDate": "2026-11-24",
        "timestamp": "2026-11-24T18:30:00Z",
        "stage": "Severe Visible Foliar Necrosis",
        "rgbVisible": True,
    },
)

PASS_BY_OFFSET = {p["dayOffset"]: p for p in TEMPORAL_PASSES}
FRONTEND_TEMPORAL_SNAPSHOTS_PATH = (
    REPO_ROOT / "frontend" / "src" / "data" / "temporalSnapshots.json"
)


def _infer_step_from_heatmap(base_heatmap: dict[str, Any]) -> int:
    res_m = int(base_heatmap.get("inferenceResolutionMeters", 50))
    return max(1, round(res_m / FARM_SPEC.pixel_size_m))


def generate_temporal_heatmap(
    base_heatmap: dict[str, Any],
    day_offset: int,
    scenario: str = "untreated",
) -> dict[str, Any]:
    """Project a spatial heatmap snapshot for a target day_offset (-21..0) and scenario."""
    if day_offset not in PASS_BY_OFFSET:
        raise ValueError(
            f"Unsupported day_offset {day_offset}. Expected one of {sorted(PASS_BY_OFFSET)}"
        )
    if scenario not in SUPPORTED_SCENARIOS:
        raise ValueError(
            f"Unsupported scenario '{scenario}'. Expected one of {SUPPORTED_SCENARIOS}"
        )

    pass_meta = PASS_BY_OFFSET[day_offset]
    step = _infer_step_from_heatmap(base_heatmap)
    cell_area_acres = ((step * FARM_SPEC.pixel_size_m) ** 2) / SQ_METERS_PER_ACRE

    progress = (day_offset + 21) / 21.0  # 0.0 at D-21 -> 1.0 at D0
    # Wave radius in 10m pixel units anchored at Zone B (62, 138)
    wave_radius_px = 11.0 + 36.0 * (progress ** 1.05)

    projected_cells: list[dict[str, Any]] = []
    at_risk_count = 0
    critical_count = 0
    zone_b_stress_values: list[float] = []
    max_blight_prob = 0.0

    for cell in base_heatmap["cells"]:
        r = int(cell["gridRow"])
        c = int(cell["gridCol"])
        base_prob = float(cell["blightProbability"])
        base_stress = float(cell["stressScore"])
        base_class = int(cell["predictedClass"])

        new_prob = base_prob
        new_stress = base_stress
        new_class = base_class

        if day_offset > -21 and base_class != 0:
            if scenario == "untreated":
                dist = math.hypot(r - HOTSPOT_CENTER_ROW, c - HOTSPOT_CENTER_COL)
                if dist <= wave_radius_px:
                    radial_decay = max(0.0, 1.0 - (dist / (wave_radius_px + 3.5)) ** 1.35)
                    spread_prob = (0.42 + 0.55 * progress) * radial_decay
                    new_prob = min(0.99, max(base_prob, spread_prob))
                    new_stress = min(0.99, max(base_stress, new_prob * 0.92 + 0.06))
                    if new_prob >= 0.35:
                        new_class = 2
            else:
                # Spot-treated at D-19: progressive containment and foliar recovery
                decay_factor = max(0.11, 1.0 - 0.88 * (progress ** 0.85))
                if base_prob >= 0.15:
                    new_prob = max(0.03, base_prob * decay_factor)
                    new_stress = max(0.06, base_stress * (0.25 + 0.75 * decay_factor))
                    new_class = 2 if new_prob >= 0.35 else 1

        new_prob = round(min(0.99, max(0.01, new_prob)), 3)
        new_stress = round(min(0.99, max(0.01, new_stress)), 3)
        risk_level = _classify_risk_level(new_class, new_prob)

        if new_prob >= 0.35 and new_class != 0:
            at_risk_count += 1
        if new_prob >= 0.85 and new_class != 0:
            critical_count += 1
        if "Zone B" in cell["zone"] and new_class != 0:
            zone_b_stress_values.append(new_stress)
        max_blight_prob = max(max_blight_prob, new_prob)

        projected_cells.append(
            {
                **cell,
                "blightProbability": new_prob,
                "stressScore": new_stress,
                "predictedClass": new_class,
                "riskLevel": risk_level,
            }
        )

    mean_zone_b_stress = (
        round(sum(zone_b_stress_values) / len(zone_b_stress_values), 3)
        if zone_b_stress_values
        else 0.0
    )

    return {
        **{k: v for k, v in base_heatmap.items() if k not in ("cells", "_rgba_grid")},
        "timestamp": pass_meta["timestamp"],
        "dayOffset": day_offset,
        "dayLabel": pass_meta["label"],
        "scenario": scenario,
        "stage": pass_meta["stage"],
        "rgbVisible": pass_meta["rgbVisible"],
        "atRiskAcreage": round(at_risk_count * cell_area_acres, 2),
        "criticalHotspotsCount": critical_count,
        "maxBlightProbability": round(max_blight_prob, 3),
        "meanZoneBStress": mean_zone_b_stress,
        "cells": projected_cells,
    }


def build_temporal_timeline_summary(
    base_heatmap: dict[str, Any],
    scenario: str = "untreated",
) -> dict[str, Any]:
    """Compute timeline KPI summaries across all 5 orbital pass dates for a scenario."""
    if scenario not in SUPPORTED_SCENARIOS:
        raise ValueError(
            f"Unsupported scenario '{scenario}'. Expected one of {SUPPORTED_SCENARIOS}"
        )

    snapshots: list[dict[str, Any]] = []
    for p in TEMPORAL_PASSES:
        hm = generate_temporal_heatmap(
            base_heatmap=base_heatmap,
            day_offset=p["dayOffset"],
            scenario=scenario,
        )
        snapshots.append(
            {
                "dayOffset": hm["dayOffset"],
                "label": hm["dayLabel"],
                "captureDate": p["captureDate"],
                "timestamp": hm["timestamp"],
                "stage": hm["stage"],
                "rgbVisible": hm["rgbVisible"],
                "atRiskAcreage": hm["atRiskAcreage"],
                "criticalHotspotsCount": hm["criticalHotspotsCount"],
                "maxBlightProbability": hm["maxBlightProbability"],
                "meanZoneBStress": hm["meanZoneBStress"],
            }
        )

    return {
        "parcelId": base_heatmap["parcelId"],
        "modelType": base_heatmap.get("modelType", "vit_hybrid"),
        "scenario": scenario,
        "snapshots": snapshots,
    }


def export_frontend_temporal_snapshots(
    base_heatmap: dict[str, Any],
    output_path: Path = FRONTEND_TEMPORAL_SNAPSHOTS_PATH,
) -> dict[str, Any]:
    """Export precomputed temporal grids for both scenarios as offline frontend fallback."""
    bundle: dict[str, Any] = {
        "parcelId": base_heatmap["parcelId"],
        "inferenceResolutionMeters": base_heatmap["inferenceResolutionMeters"],
        "passes": list(TEMPORAL_PASSES),
        "scenarios": {},
    }
    for scenario in SUPPORTED_SCENARIOS:
        scenario_maps: dict[str, Any] = {}
        for p in TEMPORAL_PASSES:
            hm = generate_temporal_heatmap(
                base_heatmap=base_heatmap,
                day_offset=p["dayOffset"],
                scenario=scenario,
            )
            # Keep only cells with elevated probability (>= 0.15) to stay lightweight for JSON bundle
            compact_cells = [c for c in hm["cells"] if c["blightProbability"] >= 0.15]
            scenario_maps[str(p["dayOffset"])] = {
                **{k: v for k, v in hm.items() if k != "cells"},
                "cells": compact_cells,
            }
        bundle["scenarios"][scenario] = scenario_maps

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(bundle, indent=2))
    return bundle


if __name__ == "__main__":
    from api.model_service import get_service

    svc = get_service()
    base_hm = svc._ensure_tiled_inference(model_type="vit_hybrid", step=4)
    exported = export_frontend_temporal_snapshots(base_hm)
    print(f"Exported temporal snapshots to {FRONTEND_TEMPORAL_SNAPSHOTS_PATH}:")
    for scen, passes in exported["scenarios"].items():
        d21_acres = passes["-21"]["atRiskAcreage"]
        d0_acres = passes["0"]["atRiskAcreage"]
        print(f"  {scen:12s}: D-21={d21_acres} ac -> D0={d0_acres} ac")
