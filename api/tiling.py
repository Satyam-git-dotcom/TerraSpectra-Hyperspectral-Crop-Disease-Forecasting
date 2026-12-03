"""Batched spatial-spectral tiled inference, pixel inspection, and PNG risk tile rendering."""

from __future__ import annotations

from datetime import datetime, timezone
import struct
from typing import Any
import zlib

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import FARM_SPEC
from src.dataset import HyperspectralPatchDataset
from src.model_vit import Hybrid3DCNNViT

SQ_METERS_PER_ACRE = 4046.8564224


def _classify_risk_level(predicted_class: int, blight_prob: float) -> str:
    if predicted_class == 0:
        return "healthy"
    if blight_prob >= 0.85:
        return "severe"
    if blight_prob >= 0.65:
        return "high"
    if blight_prob >= 0.35:
        return "moderate"
    if blight_prob >= 0.15:
        return "low"
    return "healthy"


def _determine_zone(row: int, col: int) -> str:
    if row < 100:
        return "Zone A (NW)" if col < 100 else "Zone B (NE)"
    return "Zone C (SW)" if col < 100 else "Zone D (SE)"


def _risk_rgba_color(predicted_class: int, blight_prob: float) -> tuple[int, int, int, int]:
    if predicted_class == 0 or blight_prob < 0.15:
        return (16, 185, 129, 25)
    if blight_prob >= 0.85:
        return (239, 68, 68, 230)
    if blight_prob >= 0.65:
        return (249, 115, 22, 210)
    if blight_prob >= 0.35:
        return (245, 158, 11, 175)
    return (132, 204, 22, 110)


def encode_rgba_png(rgba: np.ndarray) -> bytes:
    """Encode a (H, W, 4) uint8 numpy array into an RFC-compliant RGBA PNG byte buffer."""
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"Expected shape (H, W, 4), got {rgba.shape}")
    if rgba.dtype != np.uint8:
        rgba = np.clip(rgba, 0, 255).astype(np.uint8)

    height, width, _ = rgba.shape
    raw = bytearray()
    for row in range(height):
        raw.append(0)
        raw.extend(rgba[row].tobytes())

    compressed = zlib.compress(bytes(raw), level=6)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    header = b"\x89PNG\r\n\x1a\n"
    # Color type 6 = RGBA, bit depth = 8
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return header + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", compressed) + _chunk(b"IEND", b"")


def run_tiled_inference(
    model: nn.Module,
    model_type: str,
    pca_cube: np.ndarray,
    bounds_wgs84: dict[str, float],
    step: int = 4,
    patch_size: int = 9,
    batch_size: int = 256,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Execute batched spatial-spectral inference across a strided grid over the parcel."""
    if step < 1 or step > 20:
        raise ValueError(f"step must be between 1 and 20, got {step}")

    _, height, width = pca_cube.shape
    min_lon = float(bounds_wgs84["min_lon"])
    min_lat = float(bounds_wgs84["min_lat"])
    max_lon = float(bounds_wgs84["max_lon"])
    max_lat = float(bounds_wgs84["max_lat"])
    lon_span = max_lon - min_lon
    lat_span = max_lat - min_lat

    row_indices = list(range(0, height, step))
    col_indices = list(range(0, width, step))
    coords = [(r, c) for r in row_indices for c in col_indices]

    dummy_labels = np.zeros((height, width), dtype=np.uint8)
    dataset = HyperspectralPatchDataset(
        cube=pca_cube,
        labels=dummy_labels,
        pixel_indices=coords,
        patch_size=patch_size,
        augment=False,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    active_device = device or next(model.parameters()).device
    model.eval()

    all_probs: list[np.ndarray] = []
    with torch.no_grad():
        for batch_x, _ in loader:
            batch_x = batch_x.to(active_device)
            probs = model.predict_proba(batch_x).cpu().numpy()
            all_probs.append(probs)

    probs_arr = np.concatenate(all_probs, axis=0)  # (N, 3)

    cell_lon_width = (lon_span / width) * step
    cell_lat_height = (lat_span / height) * step

    cells: list[dict[str, Any]] = []
    rgba_grid = np.zeros((len(row_indices), len(col_indices), 4), dtype=np.uint8)

    at_risk_count = 0
    critical_count = 0

    for idx, (r, c) in enumerate(coords):
        grid_r = idx // len(col_indices)
        grid_c = idx % len(col_indices)

        p_soil, p_healthy, p_blight = probs_arr[idx]
        pred_class = int(np.argmax(probs_arr[idx]))

        blight_prob = float(np.clip(p_blight, 0.01, 0.99))
        stress_score = float(
            np.clip(blight_prob + 0.15 * max(0.0, 1.0 - float(p_healthy) - blight_prob), 0.01, 0.99)
        )
        risk_level = _classify_risk_level(pred_class, blight_prob)

        if blight_prob >= 0.35 and pred_class != 0:
            at_risk_count += 1
        if blight_prob >= 0.85 and pred_class != 0:
            critical_count += 1

        west = min_lon + (c / width) * lon_span
        east = min(max_lon, west + cell_lon_width)
        north = max_lat - (r / height) * lat_span
        south = max(min_lat, north - cell_lat_height)

        rgba_grid[grid_r, grid_c] = _risk_rgba_color(pred_class, blight_prob)

        cells.append(
            {
                "id": f"cell_{r}_{c}",
                "gridRow": r,
                "gridCol": c,
                "center": [round((west + east) / 2, 6), round((south + north) / 2, 6)],
                "polygon": [
                    [round(west, 6), round(north, 6)],
                    [round(east, 6), round(north, 6)],
                    [round(east, 6), round(south, 6)],
                    [round(west, 6), round(south, 6)],
                    [round(west, 6), round(north, 6)],
                ],
                "blightProbability": round(blight_prob, 3),
                "stressScore": round(stress_score, 3),
                "predictedClass": pred_class,
                "riskLevel": risk_level,
                "zone": _determine_zone(r, c),
            }
        )

    cell_area_acres = ((step * FARM_SPEC.pixel_size_m) ** 2) / SQ_METERS_PER_ACRE
    total_area_acres = round((height * width * (FARM_SPEC.pixel_size_m ** 2)) / SQ_METERS_PER_ACRE, 2)

    return {
        "parcelId": "TS-PARCEL-CV-01",
        "parcelName": FARM_SPEC.name,
        "modelType": model_type,
        "modelArchitecture": model.__class__.__name__,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inferenceResolutionMeters": int(step * FARM_SPEC.pixel_size_m),
        "gridShape": [len(row_indices), len(col_indices)],
        "totalAcreage": total_area_acres,
        "atRiskAcreage": round(at_risk_count * cell_area_acres, 2),
        "criticalHotspotsCount": critical_count,
        "cells": cells,
        "_rgba_grid": rgba_grid,
    }


def latlon_to_rowcol(
    lat: float,
    lon: float,
    bounds_wgs84: dict[str, float],
    height: int = FARM_SPEC.height_px,
    width: int = FARM_SPEC.width_px,
) -> tuple[int, int]:
    """Convert WGS84 lat/lon coordinates into clamped raster (row, col) pixel indices."""
    min_lon = float(bounds_wgs84["min_lon"])
    max_lon = float(bounds_wgs84["max_lon"])
    min_lat = float(bounds_wgs84["min_lat"])
    max_lat = float(bounds_wgs84["max_lat"])

    col_f = ((lon - min_lon) / max(max_lon - min_lon, 1e-9)) * (width - 1)
    row_f = ((max_lat - lat) / max(max_lat - min_lat, 1e-9)) * (height - 1)

    row = int(np.clip(round(row_f), 0, height - 1))
    col = int(np.clip(round(col_f), 0, width - 1))
    return row, col


def inspect_pixel_telemetry(
    model: nn.Module,
    model_type: str,
    pca_cube: np.ndarray,
    raw_cube_data: np.ndarray,
    wavelengths_nm: np.ndarray,
    row: int,
    col: int,
    patch_size: int = 9,
    device: torch.device | None = None,
    stride: int = 5,
) -> dict[str, Any]:
    """Run single-pixel patch inference, extract ViT attention, and sample 220-band curve."""
    _, height, width = pca_cube.shape
    if not (0 <= row < height and 0 <= col < width):
        raise ValueError(f"Pixel ({row}, {col}) outside bounds ({height}, {width})")

    dummy_labels = np.zeros((height, width), dtype=np.uint8)
    dataset = HyperspectralPatchDataset(
        cube=pca_cube,
        labels=dummy_labels,
        pixel_indices=[(row, col)],
        patch_size=patch_size,
        augment=False,
    )
    patch_x = dataset[0][0].unsqueeze(0)
    active_device = device or next(model.parameters()).device
    patch_x = patch_x.to(active_device)

    model.eval()
    with torch.no_grad():
        probs = model.predict_proba(patch_x)[0].cpu().numpy()
        spectral_attention: list[float] | None = None
        if isinstance(model, Hybrid3DCNNViT):
            attn = model.get_spectral_attention(patch_x).mean(dim=1)[0].cpu().numpy()
            spectral_attention = [round(float(v), 5) for v in attn]

    p_soil, p_healthy, p_blight = [float(v) for v in probs]
    pred_class = int(np.argmax(probs))

    sample_idx = np.arange(0, len(wavelengths_nm), stride)
    pixel_spectrum = raw_cube_data[:, row, col][sample_idx]
    pixel_wavelengths = wavelengths_nm[sample_idx]

    return {
        "row": row,
        "col": col,
        "zone": _determine_zone(row, col),
        "modelType": model_type,
        "modelArchitecture": model.__class__.__name__,
        "predictedClass": pred_class,
        "riskLevel": _classify_risk_level(pred_class, p_blight),
        "probabilities": {
            "soil": round(p_soil, 4),
            "healthy": round(p_healthy, 4),
            "blight": round(p_blight, 4),
        },
        "spectralAttention": spectral_attention,
        "spectrum": [
            {"wavelengthNm": round(float(w), 1), "reflectance": round(float(r), 4)}
            for w, r in zip(pixel_wavelengths, pixel_spectrum)
        ],
    }
