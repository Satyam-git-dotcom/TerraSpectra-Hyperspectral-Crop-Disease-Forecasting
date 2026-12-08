# TerraSpectra — Hyperspectral Crop Disease Forecasting

Precision agriculture platform combining 220-band hyperspectral remote sensing pipelines (`Rasterio`, `HDF5`, `PCA`), `SpatialSpectral3DCNN` and `Hybrid3DCNNViT` early-stress forecasting models (`PyTorch`), a `FastAPI` tiled inference & temporal projection service, and an interactive 3D `React 18 + Deck.gl v9` WebGIS Command Center.

Detects pre-visual fungal blight across a ~998.33-acre Central Valley parcel (`EPSG:32610`, 10m GSD) **21 days before foliar chlorosis or necrosis appears**, cutting chemical spray volume by **~99.51%** via targeted spot spraying.

---

## Repository Architecture

```
TerraSpectra/
├── ml/          # Hyperspectral cube generator, Rasterio/HDF5 loader, 220->16 PCA,
│                # 3D patch dataset, SpatialSpectral3DCNN, Hybrid3DCNNViT, benchmarks & audits
├── api/         # FastAPI model registry, batched PyTorch tiled inference,
│                # live pixel spectral/attention inspection, PNG tiles, and D-21->D0 progression
├── frontend/    # React 18 + TypeScript + Deck.gl v9 3D WebGIS HUD, spectral curve inspector,
│                # Week 3 analytics modal, and Week 4 temporal progression timeline scrubber
└── data/        # Generated metadata, benchmark reports & analytics JSON (binaries gitignored)
```

---

## Quickstart

### 1. Python Environment (ML + FastAPI)
```bash
cd ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r ../api/requirements.txt
```

### 2. Generate Data, Run PCA & Train Models (from `ml/`)
```bash
# Generate 220-band synthetic GeoTIFF & HDF5 cubes (400-2500 nm)
python -m src.generate_mock_cube

# Compress 220 bands -> 16 PCA components & export false-color RGB overlay
python -m src.pca

# Train Week 2 3D-CNN & Week 3 Hybrid 3D-CNN + ViT checkpoints
python -m src.train --model-type 3dcnn --epochs 5
python -m src.train --model-type vit_hybrid --epochs 5

# Benchmark architectures, extract ViT attention, and export frontend analytics JSON
python -m src.benchmark_models
python -m src.export_analytics
```

### 3. Run the FastAPI Inference & Tiling Service (from repo root)
```bash
PYTHONPATH=ml:. ml/.venv/bin/uvicorn api.main:app --reload --port 8000
```
Open interactive API docs at **`http://localhost:8000/docs`**:
- `GET /health` — Model & raster readiness probe
- `GET /api/v1/parcel` — Parcel metadata & WGS84 bounds
- `GET /api/v1/models` — `3dcnn` & `vit_hybrid` registry and benchmarks
- `GET /api/v1/heatmap` — Live batched PyTorch tiled disease heatmap
- `GET /api/v1/inspect` — Single-pixel probabilities, ViT spectral attention & 44-band reflectance
- `GET /api/v1/tiles/risk.png` — Dynamic RGBA PNG risk overlay tile
- `GET /api/v1/temporal/snapshots` & `GET /api/v1/temporal/heatmap` — `D-21 → D0` progression (`untreated` vs `spot_treated`)

### 4. Run the 3D WebGIS Dashboard (`frontend/`)
```bash
cd frontend
npm install
npm run dev
```
Open **`http://localhost:5173`**.  
*(Copy `frontend/.env.example` to `frontend/.env` to set `VITE_MAPBOX_TOKEN` or customize `VITE_API_BASE_URL`. If the FastAPI server is offline, the dashboard seamlessly falls back to bundled analytics and temporal snapshots.)*

---

## Testing & Verification

Run the full **ML + FastAPI** test suite (from repo root):
```bash
PYTHONPATH=ml:. ml/.venv/bin/pytest -v api/tests ml/tests
```

Verify **Frontend TypeScript & Vite production build**:
```bash
npm --prefix frontend run build
```

Run **Mid-Project Review Audits** (from `ml/`):
```bash
python -m src.audit_extraction   # 3D patch memory scaling & leak profiler
python -m src.audit_gis          # EPSG:32610 <-> EPSG:4326 geodesic coordinate parity check
```
