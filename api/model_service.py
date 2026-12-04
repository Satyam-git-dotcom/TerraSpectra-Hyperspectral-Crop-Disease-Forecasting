"""Thread-safe model registry and geospatial asset loader for FastAPI."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import sys
import threading
from typing import Any

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
ML_ROOT = REPO_ROOT / "ml"
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_ANALYTICS_PAYLOAD_PATH,
    DEFAULT_HDF5_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_BENCHMARK_PATH,
    DEFAULT_MODEL_CHECKPOINT,
    DEFAULT_PCA_ARRAY_PATH,
    DEFAULT_VIT_CHECKPOINT,
    FARM_SPEC,
)
from src.loader import HyperspectralCube, load_cube  # noqa: E402
from src.train import get_device, load_model_checkpoint  # noqa: E402

from api.temporal import (  # noqa: E402
    build_temporal_timeline_summary,
    generate_temporal_heatmap,
)
from api.tiling import (  # noqa: E402
    encode_rgba_png,
    inspect_pixel_telemetry,
    latlon_to_rowcol,
    run_tiled_inference,
)


class TerraSpectraService:
    """In-memory cache for trained spatial-spectral models and geospatial data."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.device: torch.device = get_device()
        self._models: dict[str, nn.Module] = {}
        self._checkpoints_meta: dict[str, dict[str, Any]] = {}
        self._pca_cube: np.ndarray | None = None
        self._raw_cube: HyperspectralCube | None = None
        self._heatmap_cache: dict[tuple[str, int], dict[str, Any]] = {}
        self._png_tile_cache: dict[tuple[str, int], bytes] = {}

    @property
    def checkpoint_paths(self) -> dict[str, Path]:
        return {
            "3dcnn": DEFAULT_MODEL_CHECKPOINT,
            "vit_hybrid": DEFAULT_VIT_CHECKPOINT,
        }

    def get_model(self, model_type: str = "vit_hybrid") -> tuple[nn.Module, dict[str, Any]]:
        """Load and cache requested PyTorch model checkpoint on first access."""
        paths = self.checkpoint_paths
        if model_type not in paths:
            raise ValueError(f"Unknown model_type '{model_type}'. Expected one of {list(paths)}")

        with self._lock:
            if model_type not in self._models:
                model, meta = load_model_checkpoint(paths[model_type], device=self.device)
                self._models[model_type] = model
                self._checkpoints_meta[model_type] = meta
            return self._models[model_type], self._checkpoints_meta[model_type]

    def warmup_available_models(self) -> list[str]:
        """Attempt to preload all checkpoints present on disk."""
        loaded: list[str] = []
        for model_type, path in self.checkpoint_paths.items():
            if path.exists():
                self.get_model(model_type)
                loaded.append(model_type)
        return loaded

    def get_pca_cube(self) -> np.ndarray:
        """Return cached (16, H, W) PCA cube array."""
        with self._lock:
            if self._pca_cube is None:
                if not DEFAULT_PCA_ARRAY_PATH.exists():
                    raise FileNotFoundError(
                        f"PCA array not found at {DEFAULT_PCA_ARRAY_PATH}"
                    )
                self._pca_cube = np.load(DEFAULT_PCA_ARRAY_PATH)
            return self._pca_cube

    def get_raw_cube(self) -> HyperspectralCube:
        """Return cached 220-band HyperspectralCube for pixel spectral curve inspection."""
        with self._lock:
            if self._raw_cube is None:
                if not DEFAULT_HDF5_PATH.exists():
                    raise FileNotFoundError(f"HDF5 cube missing at {DEFAULT_HDF5_PATH}")
                self._raw_cube = load_cube(DEFAULT_HDF5_PATH)
            return self._raw_cube

    def _ensure_tiled_inference(self, model_type: str = "vit_hybrid", step: int = 4) -> dict[str, Any]:
        cache_key = (model_type, step)
        with self._lock:
            cached = self._heatmap_cache.get(cache_key)
        if cached is not None:
            return cached

        model, _ = self.get_model(model_type)
        pca_cube = self.get_pca_cube()
        meta = self.get_parcel_metadata()
        result = run_tiled_inference(
            model=model,
            model_type=model_type,
            pca_cube=pca_cube,
            bounds_wgs84=meta["bounds_wgs84"],
            step=step,
            device=self.device,
        )
        with self._lock:
            self._heatmap_cache[cache_key] = result
        return result

    def get_heatmap(
        self,
        model_type: str = "vit_hybrid",
        step: int = 4,
        min_prob: float = 0.0,
        zone: str | None = None,
    ) -> dict[str, Any]:
        """Return inferred heatmap cells filtered by threshold and optional quadrant zone."""
        full = self._ensure_tiled_inference(model_type=model_type, step=step)
        cells = full["cells"]
        if min_prob > 0.0:
            cells = [c for c in cells if c["blightProbability"] >= min_prob]
        if zone:
            zone_lower = zone.lower()
            cells = [c for c in cells if zone_lower in c["zone"].lower()]

        return {k: v for k, v in full.items() if k != "_rgba_grid"} | {"cells": cells}

    def get_risk_tile_png(self, model_type: str = "vit_hybrid", step: int = 4) -> bytes:
        """Render and cache an RGBA PNG risk raster tile from inferred probabilities."""
        cache_key = (model_type, step)
        with self._lock:
            cached_png = self._png_tile_cache.get(cache_key)
        if cached_png is not None:
            return cached_png

        full = self._ensure_tiled_inference(model_type=model_type, step=step)
        png_bytes = encode_rgba_png(full["_rgba_grid"])
        with self._lock:
            self._png_tile_cache[cache_key] = png_bytes
        return png_bytes

    def inspect_pixel(
        self,
        model_type: str = "vit_hybrid",
        row: int | None = None,
        col: int | None = None,
        lat: float | None = None,
        lon: float | None = None,
    ) -> dict[str, Any]:
        """Inspect single pixel neural prediction, ViT attention, and 220-band spectrum."""
        pca_cube = self.get_pca_cube()
        raw_cube = self.get_raw_cube()
        meta = self.get_parcel_metadata()
        model, _ = self.get_model(model_type)

        if row is None or col is None:
            if lat is None or lon is None:
                raise ValueError("Provide either (row, col) or (lat, lon) coordinates")
            row, col = latlon_to_rowcol(
                lat=lat,
                lon=lon,
                bounds_wgs84=meta["bounds_wgs84"],
                height=pca_cube.shape[1],
                width=pca_cube.shape[2],
            )

        return inspect_pixel_telemetry(
            model=model,
            model_type=model_type,
            pca_cube=pca_cube,
            raw_cube_data=raw_cube.data,
            wavelengths_nm=raw_cube.wavelengths_nm,
            row=row,
            col=col,
            device=self.device,
        )

    def get_temporal_snapshots(
        self,
        model_type: str = "vit_hybrid",
        step: int = 5,
        scenario: str = "untreated",
    ) -> dict[str, Any]:
        """Return multi-pass temporal timeline metrics across D-21 -> D0."""
        base = self._ensure_tiled_inference(model_type=model_type, step=step)
        return build_temporal_timeline_summary(base_heatmap=base, scenario=scenario)

    def get_temporal_heatmap(
        self,
        day_offset: int = -21,
        scenario: str = "untreated",
        model_type: str = "vit_hybrid",
        step: int = 5,
        min_prob: float = 0.0,
    ) -> dict[str, Any]:
        """Return spatial heatmap grid projected to a specific temporal pass & scenario."""
        base = self._ensure_tiled_inference(model_type=model_type, step=step)
        projected = generate_temporal_heatmap(
            base_heatmap=base,
            day_offset=day_offset,
            scenario=scenario,
        )
        if min_prob > 0.0:
            projected["cells"] = [
                c for c in projected["cells"] if c["blightProbability"] >= min_prob
            ]
        return projected

    def get_parcel_metadata(self) -> dict[str, Any]:
        """Read farm_metadata.json and enrich with spectral band bounds."""
        if not DEFAULT_METADATA_PATH.exists():
            raise FileNotFoundError(f"Parcel metadata missing at {DEFAULT_METADATA_PATH}")
        data = json.loads(DEFAULT_METADATA_PATH.read_text())
        data["wavelength_range_nm"] = (
            f"{int(FARM_SPEC.wavelength_min_nm)}-{int(FARM_SPEC.wavelength_max_nm)} nm"
        )
        return data

    def get_analytics_payload(self) -> dict[str, Any]:
        """Read precomputed Week 3 analytics payload JSON."""
        if not DEFAULT_ANALYTICS_PAYLOAD_PATH.exists():
            raise FileNotFoundError(
                f"Analytics payload missing at {DEFAULT_ANALYTICS_PAYLOAD_PATH}"
            )
        return json.loads(DEFAULT_ANALYTICS_PAYLOAD_PATH.read_text())

    def get_models_registry(self) -> list[dict[str, Any]]:
        """Assemble metadata and benchmark KPIs for all configured architectures."""
        benchmark_models: dict[str, Any] = {}
        if DEFAULT_MODEL_BENCHMARK_PATH.exists():
            benchmark_models = json.loads(DEFAULT_MODEL_BENCHMARK_PATH.read_text()).get(
                "models", {}
            )

        arch_names = {
            "3dcnn": "SpatialSpectral3DCNN",
            "vit_hybrid": "Hybrid3DCNNViT",
        }
        entries: list[dict[str, Any]] = []

        for model_type, ckpt_path in self.checkpoint_paths.items():
            bench = benchmark_models.get(model_type, {})
            loaded_model = self._models.get(model_type)
            entries.append(
                {
                    "model_type": model_type,
                    "architecture": bench.get("architecture", arch_names[model_type]),
                    "checkpoint_file": ckpt_path.name,
                    "checkpoint_available": ckpt_path.exists(),
                    "loaded": loaded_model is not None,
                    "total_parameters": (
                        int(loaded_model.count_parameters())
                        if loaded_model is not None and hasattr(loaded_model, "count_parameters")
                        else bench.get("total_parameters")
                    ),
                    "val_accuracy": bench.get("accuracy"),
                    "blight_f1": bench.get("blight_f1"),
                    "blight_recall": bench.get("blight_recall"),
                    "avg_inference_ms_per_sample": bench.get("avg_inference_ms_per_sample"),
                }
            )
        return entries


@lru_cache(maxsize=1)
def get_service() -> TerraSpectraService:
    """Provide singleton TerraSpectraService instance for FastAPI dependencies."""
    return TerraSpectraService()
