"""End-to-end integration test suite for the complete Week 3 milestone.

Verifies:
1. Trained Hybrid3DCNNViT checkpoint loading and validation performance.
2. Spatial-spectral ViT inference on Zone B fungal blight vs healthy & soil patches.
3. Normalized [CLS] spectral attention map extraction across 16 PCA components.
4. Comparative benchmark metrics and synced backend/frontend Week 3 analytics payloads.
"""

import json

import numpy as np
import torch

from src.config import (
    DEFAULT_ANALYTICS_PAYLOAD_PATH,
    DEFAULT_HDF5_PATH,
    DEFAULT_MODEL_BENCHMARK_PATH,
    DEFAULT_PCA_ARRAY_PATH,
    DEFAULT_VIT_CHECKPOINT,
    FARM_SPEC,
    FRONTEND_ANALYTICS_PAYLOAD_PATH,
)
from src.dataset import HyperspectralPatchDataset
from src.loader import load_cube
from src.model_vit import Hybrid3DCNNViT
from src.train import load_model_checkpoint


def test_full_week3_end_to_end_pipeline() -> None:
    # 1. Verify required Week 3 artifacts exist
    assert DEFAULT_PCA_ARRAY_PATH.exists(), "16-band PCA array must exist"
    assert DEFAULT_VIT_CHECKPOINT.exists(), "Trained Hybrid3DCNNViT checkpoint must exist"
    assert DEFAULT_MODEL_BENCHMARK_PATH.exists(), "Model benchmark JSON must exist"
    assert DEFAULT_ANALYTICS_PAYLOAD_PATH.exists(), "Backend analytics payload must exist"
    assert FRONTEND_ANALYTICS_PAYLOAD_PATH.exists(), "Frontend analytics payload must exist"

    pca_cube = np.load(DEFAULT_PCA_ARRAY_PATH)
    assert pca_cube.shape == (16, FARM_SPEC.height_px, FARM_SPEC.width_px)

    raw_cube = load_cube(DEFAULT_HDF5_PATH)
    labels = raw_cube.labels
    assert labels is not None

    # 2. Restore trained Hybrid3DCNNViT checkpoint
    vit_model, ckpt = load_model_checkpoint(DEFAULT_VIT_CHECKPOINT, device=torch.device("cpu"))
    assert isinstance(vit_model, Hybrid3DCNNViT)
    assert ckpt["model_type"] == "vit_hybrid"
    assert ckpt["val_metrics"]["accuracy"] >= 0.95
    assert ckpt["val_metrics"]["blight_recall"] >= 0.95

    # 3. Extract Zone B blight, Zone A healthy, and corridor soil patches
    blight_coords = [(62, 138), (61, 137), (63, 139)]
    healthy_coords = [(30, 40), (35, 45)]
    soil_coords = [(100, 50), (50, 100)]
    test_coords = blight_coords + healthy_coords + soil_coords

    dataset = HyperspectralPatchDataset(
        cube=pca_cube,
        labels=labels,
        pixel_indices=test_coords,
        patch_size=9,
        augment=False,
    )
    batch_x = torch.stack([dataset[i][0] for i in range(len(dataset))])

    with torch.no_grad():
        probs = vit_model.predict_proba(batch_x)
        attn = vit_model.get_spectral_attention(batch_x)

    assert probs.shape == (len(test_coords), 3)
    for i in range(len(blight_coords)):
        assert probs[i, 2].item() > 0.70, f"Expected high ViT blight prob, got {probs[i, 2].item()}"
    for i in range(len(blight_coords), len(blight_coords) + len(healthy_coords)):
        assert probs[i, 1].item() > 0.80, f"Expected high ViT healthy prob, got {probs[i, 1].item()}"
    for i in range(len(blight_coords) + len(healthy_coords), len(test_coords)):
        assert probs[i, 0].item() > 0.70, f"Expected high ViT soil prob, got {probs[i, 0].item()}"

    # 4. Verify spectral attention maps are properly normalized across 16 components
    assert attn.shape == (len(test_coords), 4, 16)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(len(test_coords), 4), atol=1e-5)

    # 5. Verify backend and frontend Week 3 analytics payload parity
    backend_payload = json.loads(DEFAULT_ANALYTICS_PAYLOAD_PATH.read_text())
    frontend_payload = json.loads(FRONTEND_ANALYTICS_PAYLOAD_PATH.read_text())
    assert backend_payload == frontend_payload

    assert "3dcnn" in backend_payload["modelBenchmark"]
    assert "vit_hybrid" in backend_payload["modelBenchmark"]
    assert backend_payload["spectralCurves"]["sampledCount"] == 44
    assert len(backend_payload["quadrantRisk"]) == 4
    assert len(backend_payload["degradationTrajectory"]["points"]) == 22
