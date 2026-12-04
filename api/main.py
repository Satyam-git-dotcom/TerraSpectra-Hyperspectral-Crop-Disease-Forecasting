"""FastAPI application entry point for TerraSpectra geospatial & ML endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware

from api.model_service import TerraSpectraService, get_service
from api.schemas import (
    AnalyticsSummaryResponse,
    HealthResponse,
    HeatmapPredictionResponse,
    ModelsRegistryResponse,
    ParcelMetadataResponse,
    PixelInspectResponse,
    TemporalHeatmapResponse,
    TemporalTimelineResponse,
)
from src.config import DEFAULT_ANALYTICS_PAYLOAD_PATH, DEFAULT_PCA_ARRAY_PATH


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warm up available PyTorch checkpoints on API startup."""
    service = get_service()
    service.warmup_available_models()
    yield


app = FastAPI(
    title="TerraSpectra Geospatial & Hyperspectral Inference API",
    description="Real-time hyperspectral crop disease forecasting, tiled inference, and analytics service.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health_check(service: TerraSpectraService = Depends(get_service)) -> HealthResponse:
    """Readiness probe reporting loaded neural models and cached asset availability."""
    service.warmup_available_models()
    registry = service.get_models_registry()
    loaded_names = [entry["model_type"] for entry in registry if entry["loaded"]]
    return HealthResponse(
        status="ok",
        device=str(service.device),
        models_loaded=loaded_names,
        pca_cube_ready=DEFAULT_PCA_ARRAY_PATH.exists(),
        analytics_ready=DEFAULT_ANALYTICS_PAYLOAD_PATH.exists(),
    )


@app.get("/api/v1/parcel", response_model=ParcelMetadataResponse, tags=["geospatial"])
def get_parcel_metadata(
    service: TerraSpectraService = Depends(get_service),
) -> ParcelMetadataResponse:
    """Return parcel CRS, WGS84 bounds, center coordinates, and cube dimensions."""
    try:
        data = service.get_parcel_metadata()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ParcelMetadataResponse(**data)


@app.get("/api/v1/models", response_model=ModelsRegistryResponse, tags=["models"])
def list_models(
    service: TerraSpectraService = Depends(get_service),
) -> ModelsRegistryResponse:
    """Return available spatial-spectral model architectures and validation metrics."""
    service.warmup_available_models()
    return ModelsRegistryResponse(
        default_model="vit_hybrid",
        device=str(service.device),
        models=service.get_models_registry(),
    )


@app.get("/api/v1/analytics", response_model=AnalyticsSummaryResponse, tags=["analytics"])
def get_analytics_summary(
    service: TerraSpectraService = Depends(get_service),
) -> AnalyticsSummaryResponse:
    """Serve precomputed parcel analytics, spectral signatures, and 21-day trajectory."""
    try:
        payload = service.get_analytics_payload()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return AnalyticsSummaryResponse(**payload)


@app.get("/api/v1/heatmap", response_model=HeatmapPredictionResponse, tags=["inference"])
def predict_heatmap_tiles(
    model_type: str = Query("vit_hybrid", pattern="^(3dcnn|vit_hybrid)$"),
    step: int = Query(4, ge=2, le=10),
    min_prob: float = Query(0.0, ge=0.0, le=1.0),
    zone: str | None = Query(None),
    service: TerraSpectraService = Depends(get_service),
) -> HeatmapPredictionResponse:
    """Run (or serve cached) batched spatial-spectral inference over the parcel grid."""
    try:
        payload = service.get_heatmap(
            model_type=model_type,
            step=step,
            min_prob=min_prob,
            zone=zone,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return HeatmapPredictionResponse(**payload)


@app.get("/api/v1/inspect", response_model=PixelInspectResponse, tags=["inference"])
def inspect_pixel(
    row: int | None = Query(None, ge=0, le=200),
    col: int | None = Query(None, ge=0, le=200),
    lat: float | None = Query(None),
    lon: float | None = Query(None),
    model_type: str = Query("vit_hybrid", pattern="^(3dcnn|vit_hybrid)$"),
    service: TerraSpectraService = Depends(get_service),
) -> PixelInspectResponse:
    """Inspect a single parcel pixel's prediction, ViT attention, and spectral curve."""
    try:
        payload = service.inspect_pixel(
            model_type=model_type,
            row=row,
            col=col,
            lat=lat,
            lon=lon,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return PixelInspectResponse(**payload)


@app.get("/api/v1/tiles/risk.png", tags=["tiles"])
def get_risk_raster_tile(
    model_type: str = Query("vit_hybrid", pattern="^(3dcnn|vit_hybrid)$"),
    step: int = Query(4, ge=2, le=10),
    service: TerraSpectraService = Depends(get_service),
) -> Response:
    """Serve dynamic RGBA PNG disease risk raster tile for Deck.gl BitmapLayer."""
    try:
        png_bytes = service.get_risk_tile_png(model_type=model_type, step=step)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(content=png_bytes, media_type="image/png")


@app.get("/api/v1/temporal/snapshots", response_model=TemporalTimelineResponse, tags=["temporal"])
def get_temporal_snapshots(
    scenario: str = Query("untreated", pattern="^(untreated|spot_treated)$"),
    model_type: str = Query("vit_hybrid", pattern="^(3dcnn|vit_hybrid)$"),
    step: int = Query(5, ge=2, le=10),
    service: TerraSpectraService = Depends(get_service),
) -> TemporalTimelineResponse:
    """Return multi-pass temporal disease progression summaries across D-21 to D0."""
    try:
        payload = service.get_temporal_snapshots(
            model_type=model_type,
            step=step,
            scenario=scenario,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return TemporalTimelineResponse(**payload)


@app.get("/api/v1/temporal/heatmap", response_model=TemporalHeatmapResponse, tags=["temporal"])
def get_temporal_heatmap(
    day_offset: int = Query(-21),
    scenario: str = Query("untreated", pattern="^(untreated|spot_treated)$"),
    model_type: str = Query("vit_hybrid", pattern="^(3dcnn|vit_hybrid)$"),
    step: int = Query(5, ge=2, le=10),
    min_prob: float = Query(0.0, ge=0.0, le=1.0),
    service: TerraSpectraService = Depends(get_service),
) -> TemporalHeatmapResponse:
    """Return spatial heatmap grid projected to a historical or forecast revisit pass."""
    try:
        payload = service.get_temporal_heatmap(
            day_offset=day_offset,
            scenario=scenario,
            model_type=model_type,
            step=step,
            min_prob=min_prob,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return TemporalHeatmapResponse(**payload)
