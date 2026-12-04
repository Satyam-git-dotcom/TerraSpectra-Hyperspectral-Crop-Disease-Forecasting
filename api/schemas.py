"""Pydantic v2 response schemas for the TerraSpectra FastAPI backend."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    service: str = "terraspectra-api"
    version: str = "1.0.0"
    device: str
    models_loaded: list[str]
    pca_cube_ready: bool
    analytics_ready: bool


class BoundsWGS84(BaseModel):
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float


class CenterWGS84(BaseModel):
    lon: float
    lat: float


class ParcelMetadataResponse(BaseModel):
    name: str
    crs: str
    shape: list[int]
    pixel_size_m: float
    total_acres: float
    blight_zone_acres: float
    bounds_wgs84: BoundsWGS84
    center_wgs84: CenterWGS84
    geotiff: str
    hdf5: str
    wavelength_range_nm: str = "400-2500 nm"


class ModelInfoEntry(BaseModel):
    model_type: str
    architecture: str
    checkpoint_file: str
    checkpoint_available: bool
    loaded: bool
    total_parameters: int | None = None
    val_accuracy: float | None = None
    blight_f1: float | None = None
    blight_recall: float | None = None
    avg_inference_ms_per_sample: float | None = None


class ModelsRegistryResponse(BaseModel):
    default_model: str
    device: str
    models: list[ModelInfoEntry]


class AnalyticsSummaryResponse(BaseModel):
    generatedAt: str
    parcelSummary: dict[str, Any]
    modelBenchmark: dict[str, Any]
    modelComparison: dict[str, Any]
    vitSpectralAttention: dict[str, Any]
    quadrantRisk: list[dict[str, Any]]
    spectralCurves: dict[str, Any]
    degradationTrajectory: dict[str, Any]


class HeatmapCell(BaseModel):
    id: str
    gridRow: int
    gridCol: int
    center: list[float]
    polygon: list[list[float]]
    blightProbability: float
    stressScore: float
    predictedClass: int
    riskLevel: str
    zone: str


class HeatmapPredictionResponse(BaseModel):
    parcelId: str
    parcelName: str
    modelType: str
    modelArchitecture: str
    timestamp: str
    inferenceResolutionMeters: int
    gridShape: list[int]
    totalAcreage: float
    atRiskAcreage: float
    criticalHotspotsCount: int
    cells: list[HeatmapCell]


class PixelSpectralPoint(BaseModel):
    wavelengthNm: float
    reflectance: float


class PixelInspectResponse(BaseModel):
    row: int
    col: int
    zone: str
    modelType: str
    modelArchitecture: str
    predictedClass: int
    riskLevel: str
    probabilities: dict[str, float]
    spectralAttention: list[float] | None = None
    spectrum: list[PixelSpectralPoint]


class TemporalSnapshotEntry(BaseModel):
    dayOffset: int
    label: str
    captureDate: str
    timestamp: str
    stage: str
    rgbVisible: bool
    atRiskAcreage: float
    criticalHotspotsCount: int
    maxBlightProbability: float
    meanZoneBStress: float


class TemporalTimelineResponse(BaseModel):
    parcelId: str
    modelType: str
    scenario: str
    snapshots: list[TemporalSnapshotEntry]


class TemporalHeatmapResponse(HeatmapPredictionResponse):
    dayOffset: int
    dayLabel: str
    scenario: str
    stage: str
    rgbVisible: bool
    maxBlightProbability: float
    meanZoneBStress: float
