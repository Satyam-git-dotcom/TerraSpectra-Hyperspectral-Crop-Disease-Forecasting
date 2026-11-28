"""Unit tests for the Week 3 ML analytics payload exporter."""

import json
from pathlib import Path

import numpy as np

from src.export_analytics import (
    compute_quadrant_risk_breakdown,
    compute_sampled_spectral_curves,
    export_analytics_payload,
)
from src.generate_mock_cube import write_outputs


def test_quadrant_risk_breakdown_totals_and_zone_b_hotspot() -> None:
    labels = np.ones((201, 201), dtype=np.uint8)
    labels[99:102, :] = 0
    labels[:, 99:102] = 0
    # Inject blight hotspot exclusively in Zone B (rows < 99, cols >= 102)
    labels[55:65, 130:145] = 2

    quadrants = compute_quadrant_risk_breakdown(labels)
    assert len(quadrants) == 4

    by_code = {q["code"]: q for q in quadrants}
    assert by_code["Zone A"]["atRiskAcres"] == 0.0
    assert by_code["Zone B"]["atRiskAcres"] > 3.0
    assert by_code["Zone B"]["status"] == "critical"
    assert by_code["Zone C"]["atRiskAcres"] == 0.0
    assert by_code["Zone D"]["atRiskAcres"] == 0.0


def test_sampled_spectral_curves_and_diagnostics() -> None:
    wl = np.linspace(400.0, 2500.0, 220, dtype=np.float32)
    cube = np.full((220, 10, 10), 0.35, dtype=np.float32)
    labels = np.ones((10, 10), dtype=np.uint8)
    labels[0:2, :] = 0
    labels[5:8, 5:8] = 2

    # Simulate Red-Edge drop (~720nm) and SWIR increase (~1650nm) for blight pixels
    red_edge_idx = (wl >= 690) & (wl <= 760)
    swir_idx = (wl >= 1550) & (wl <= 2200)
    cube[red_edge_idx, 5:8, 5:8] -= 0.12
    cube[swir_idx, 5:8, 5:8] += 0.09

    curves = compute_sampled_spectral_curves(cube, labels, wl, stride=5)
    assert curves["bandCountTotal"] == 220
    assert curves["sampledCount"] == 44
    assert len(curves["wavelengthsNm"]) == 44
    assert len(curves["healthyMean"]) == 44
    assert len(curves["blightMean"]) == 44
    assert curves["diagnostics"]["redEdgeMeanShift"] < 0
    assert curves["diagnostics"]["swirMoistureMeanShift"] > 0


def test_export_analytics_payload_end_to_end(tmp_path: Path) -> None:
    tif_path = tmp_path / "farm.tif"
    h5_path = tmp_path / "farm.h5"
    meta_path = tmp_path / "meta.json"
    write_outputs(geotiff_path=tif_path, hdf5_path=h5_path, metadata_path=meta_path)

    benchmark_path = tmp_path / "benchmark.json"
    mock_benchmark = {
        "models": {"3dcnn": {"accuracy": 0.99}, "vit_hybrid": {"accuracy": 0.985}},
        "comparison": {"winner_by_blight_f1": "vit_hybrid"},
        "vit_spectral_attention": {
            "component_labels": [f"PC{i+1}" for i in range(16)],
            "healthy_attention_weights": [1 / 16] * 16,
            "blight_attention_weights": [1 / 16] * 16,
            "blight_minus_healthy_shift": [0.0] * 16,
            "top_blight_components": [],
        },
    }
    benchmark_path.write_text(json.dumps(mock_benchmark))

    out_backend = tmp_path / "analytics.json"
    out_frontend = tmp_path / "frontend_analytics.json"

    payload = export_analytics_payload(
        hdf5_path=h5_path,
        benchmark_path=benchmark_path,
        output_path=out_backend,
        frontend_path=out_frontend,
    )

    assert out_backend.exists()
    assert out_frontend.exists()
    assert abs(payload["parcelSummary"]["totalAcres"] - 998.33) < 0.1
    assert len(payload["quadrantRisk"]) == 4
    assert payload["spectralCurves"]["sampledCount"] == 44
