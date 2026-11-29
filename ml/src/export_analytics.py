"""Export parcel spectral analytics, quadrant risk metrics, and ViT attention data for the frontend."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.benchmark_models import run_model_benchmark
from src.config import (
    DEFAULT_ANALYTICS_PAYLOAD_PATH,
    DEFAULT_HDF5_PATH,
    DEFAULT_MODEL_BENCHMARK_PATH,
    DEFAULT_PCA_ARRAY_PATH,
    FARM_SPEC,
    FRONTEND_ANALYTICS_PAYLOAD_PATH,
)
from src.loader import load_cube
from src.pca import run_pca_pipeline

SQ_METERS_PER_ACRE = 4046.8564224

QUADRANT_DEFINITIONS = [
    {
        "id": "quad-a",
        "code": "Zone A",
        "name": "Field Quadrant A (NW)",
        "crop": "Almonds",
        "variety": "Nonpareil / Monterey",
        "row_slice": slice(0, 99),
        "col_slice": slice(0, 99),
    },
    {
        "id": "quad-b",
        "code": "Zone B",
        "name": "Field Quadrant B (NE)",
        "crop": "Processing Tomato",
        "variety": "Heinz 1301",
        "row_slice": slice(0, 99),
        "col_slice": slice(102, 201),
    },
    {
        "id": "quad-c",
        "code": "Zone C",
        "name": "Field Quadrant C (SW)",
        "crop": "Pistachios",
        "variety": "Kerman / Peter",
        "row_slice": slice(102, 201),
        "col_slice": slice(0, 99),
    },
    {
        "id": "quad-d",
        "code": "Zone D",
        "name": "Field Quadrant D (SE)",
        "crop": "Upland Cotton",
        "variety": "DP 1646 B2XF",
        "row_slice": slice(102, 201),
        "col_slice": slice(102, 201),
    },
]


def _px_to_acres(pixel_count: int, pixel_size_m: float = FARM_SPEC.pixel_size_m) -> float:
    return round((pixel_count * (pixel_size_m ** 2)) / SQ_METERS_PER_ACRE, 2)


def compute_quadrant_risk_breakdown(
    labels: np.ndarray,
    pixel_size_m: float = FARM_SPEC.pixel_size_m,
) -> list[dict[str, Any]]:
    """Compute per-quadrant crop acreage split across healthy vs pre-visual blight."""
    breakdown: list[dict[str, Any]] = []

    for q in QUADRANT_DEFINITIONS:
        sub = labels[q["row_slice"], q["col_slice"]]
        total_px = int(sub.size)
        blight_px = int(np.sum(sub == 2))
        healthy_px = int(np.sum(sub == 1))
        soil_px = int(np.sum(sub == 0))

        total_acres = _px_to_acres(total_px, pixel_size_m)
        blight_acres = _px_to_acres(blight_px, pixel_size_m)
        healthy_acres = _px_to_acres(healthy_px, pixel_size_m)
        risk_pct = round((blight_px / max(total_px, 1)) * 100.0, 2)

        breakdown.append(
            {
                "id": q["id"],
                "code": q["code"],
                "name": q["name"],
                "crop": q["crop"],
                "variety": q["variety"],
                "totalAcres": total_acres,
                "healthyAcres": healthy_acres,
                "atRiskAcres": blight_acres,
                "soilAcres": _px_to_acres(soil_px, pixel_size_m),
                "riskPercent": risk_pct,
                "status": "critical" if risk_pct >= 1.5 else "nominal",
            }
        )

    return breakdown


def compute_sampled_spectral_curves(
    cube: np.ndarray,
    labels: np.ndarray,
    wavelengths_nm: np.ndarray,
    stride: int = 5,
) -> dict[str, Any]:
    """Compute mean reflectance curves across 400-2500 nm for healthy, blight, and soil pixels."""
    indices = np.arange(0, len(wavelengths_nm), stride)
    sampled_wl = wavelengths_nm[indices]

    def _mean_for_class(class_id: int) -> list[float]:
        mask = labels == class_id
        if not np.any(mask):
            return [0.0] * len(indices)
        # Shape: (bands, N_pixels) -> mean across pixels -> downsample by stride
        mean_curve = cube[:, mask].mean(axis=1)[indices]
        return [round(float(v), 4) for v in mean_curve]

    healthy_curve = _mean_for_class(1)
    blight_curve = _mean_for_class(2)
    soil_curve = _mean_for_class(0)

    # Diagnostic band window summary: Red-Edge (690-760 nm) and SWIR (1550-2200 nm)
    red_edge_mask = (sampled_wl >= 690.0) & (sampled_wl <= 760.0)
    swir_mask = (sampled_wl >= 1550.0) & (sampled_wl <= 2200.0)
    h_arr = np.array(healthy_curve)
    b_arr = np.array(blight_curve)

    red_edge_delta = (
        round(float(np.mean(b_arr[red_edge_mask] - h_arr[red_edge_mask])), 4)
        if np.any(red_edge_mask)
        else 0.0
    )
    swir_delta = (
        round(float(np.mean(b_arr[swir_mask] - h_arr[swir_mask])), 4)
        if np.any(swir_mask)
        else 0.0
    )

    return {
        "bandCountTotal": int(len(wavelengths_nm)),
        "sampledCount": int(len(indices)),
        "wavelengthsNm": [round(float(w), 1) for w in sampled_wl],
        "healthyMean": healthy_curve,
        "blightMean": blight_curve,
        "soilMean": soil_curve,
        "diagnostics": {
            "redEdgeMeanShift": red_edge_delta,
            "swirMoistureMeanShift": swir_delta,
        },
    }


def compute_degradation_trajectory(
    initial_at_risk_acres: float,
    days: int = 21,
) -> dict[str, Any]:
    """Model 21-day pre-visual foliar chlorophyll decline and outbreak expansion."""
    points: list[dict[str, Any]] = []
    # Logistic progression from pre-visual cellular stress (Day -21) to visible necrosis (Day 0)
    for offset in range(-days, 1):
        progress = (offset + days) / max(days, 1)  # 0.0 -> 1.0
        logistic = 1.0 / (1.0 + np.exp(-7.5 * (progress - 0.58)))

        healthy_idx = round(0.88 + 0.006 * np.sin(offset * 0.45), 3)
        untreated_idx = round(max(0.32, 0.82 - 0.48 * logistic), 3)
        # Early precision spraying at Day -19 arrests fungal growth and restores canopy vigor
        recovery = 1.0 / (1.0 + np.exp(-6.0 * (progress - 0.28)))
        treated_idx = round(0.79 + 0.07 * recovery, 3)

        untreated_acres = round(
            initial_at_risk_acres * (1.0 + 13.0 * (logistic ** 1.15)),
            2,
        )
        treated_acres = round(
            initial_at_risk_acres * (1.0 + 0.05 * min(progress * 3.0, 1.0)),
            2,
        )

        points.append(
            {
                "dayOffset": int(offset),
                "label": f"D{offset}" if offset < 0 else "D0",
                "healthyChlorophyllIndex": float(healthy_idx),
                "untreatedHotspotIndex": float(untreated_idx),
                "spotTreatedHotspotIndex": float(treated_idx),
                "untreatedAffectedAcres": float(untreated_acres),
                "spotTreatedAffectedAcres": float(treated_acres),
            }
        )

    return {
        "leadDays": days,
        "rgbVisibleStartOffset": -5,
        "baselineAtRiskAcres": round(float(initial_at_risk_acres), 2),
        "projectedUntreatedDay0Acres": points[-1]["untreatedAffectedAcres"],
        "projectedTreatedDay0Acres": points[-1]["spotTreatedAffectedAcres"],
        "points": points,
    }


def export_analytics_payload(
    hdf5_path: Path = DEFAULT_HDF5_PATH,
    benchmark_path: Path = DEFAULT_MODEL_BENCHMARK_PATH,
    output_path: Path = DEFAULT_ANALYTICS_PAYLOAD_PATH,
    frontend_path: Path | None = FRONTEND_ANALYTICS_PAYLOAD_PATH,
) -> dict[str, Any]:
    """Generate and persist complete Week 3 analytics payload for backend and frontend."""
    raw_cube = load_cube(hdf5_path)
    if raw_cube.labels is None:
        raise ValueError(f"Ground truth labels missing in {hdf5_path}")

    if benchmark_path.exists():
        benchmark = json.loads(benchmark_path.read_text())
    else:
        if not DEFAULT_PCA_ARRAY_PATH.exists():
            run_pca_pipeline()
        pca_cube = np.load(DEFAULT_PCA_ARRAY_PATH)
        benchmark = run_model_benchmark(
            cube=pca_cube,
            labels=raw_cube.labels,
            output_path=benchmark_path,
        )

    quadrants = compute_quadrant_risk_breakdown(raw_cube.labels)
    spectral_curves = compute_sampled_spectral_curves(
        cube=raw_cube.data,
        labels=raw_cube.labels,
        wavelengths_nm=raw_cube.wavelengths_nm,
        stride=5,
    )

    total_pixels = int(raw_cube.labels.size)
    corridor_pixels = int(np.sum(raw_cube.labels == 0))
    blight_pixels = int(np.sum(raw_cube.labels == 2))
    at_risk_acres = _px_to_acres(blight_pixels)

    degradation_trajectory = compute_degradation_trajectory(
        initial_at_risk_acres=at_risk_acres,
        days=21,
    )

    payload: dict[str, Any] = {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parcelSummary": {
            "name": FARM_SPEC.name,
            "totalAcres": _px_to_acres(total_pixels),
            "corridorAcres": _px_to_acres(corridor_pixels),
            "atRiskAcres": at_risk_acres,
            "earlyWarningDays": 21,
        },
        "modelBenchmark": benchmark["models"],
        "modelComparison": benchmark["comparison"],
        "vitSpectralAttention": benchmark["vit_spectral_attention"],
        "quadrantRisk": quadrants,
        "spectralCurves": spectral_curves,
        "degradationTrajectory": degradation_trajectory,
    }

    serialized = json.dumps(payload, indent=2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(serialized)

    if frontend_path is not None:
        frontend_path.parent.mkdir(parents=True, exist_ok=True)
        frontend_path.write_text(serialized)

    return payload


if __name__ == "__main__":
    result = export_analytics_payload()
    print(f"Analytics payload exported ({result['spectralCurves']['sampledCount']} spectral samples):")
    print(f"  Backend:  {DEFAULT_ANALYTICS_PAYLOAD_PATH}")
    print(f"  Frontend: {FRONTEND_ANALYTICS_PAYLOAD_PATH}")
    for q in result["quadrantRisk"]:
        print(
            f"  {q['code']} ({q['crop']}): {q['totalAcres']} ac total | "
            f"{q['atRiskAcres']} ac at risk ({q['riskPercent']}%)"
        )
