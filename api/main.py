"""FastAPI application entry point for TerraSpectra geospatial & ML endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.model_service import TerraSpectraService, get_service
from api.schemas import (
    AnalyticsSummaryResponse,
    HealthResponse,
    ModelsRegistryResponse,
    ParcelMetadataResponse,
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
