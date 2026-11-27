"""Unit tests for comparative model benchmarking and ViT attention profiling."""

from pathlib import Path

import numpy as np
import torch

from src.benchmark_models import run_model_benchmark


def test_run_model_benchmark_and_attention_profile(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    depth, height, width = 16, 25, 25
    cube = rng.normal(0.0, 1.0, size=(depth, height, width)).astype(np.float32)

    labels = np.ones((height, width), dtype=np.uint8)
    labels[0:4, :] = 0  # Bare soil
    labels[10:15, 10:15] = 2  # Blight cluster
    # Inject distinct signal into blight cluster so models have real structure
    cube[:3, 10:15, 10:15] += 2.5

    cnn_ckpt = tmp_path / "cnn.pt"
    vit_ckpt = tmp_path / "vit.pt"
    out_json = tmp_path / "benchmark.json"

    report = run_model_benchmark(
        cube=cube,
        labels=labels,
        cnn_checkpoint=cnn_ckpt,
        vit_checkpoint=vit_ckpt,
        output_path=out_json,
        epochs=1,
        batch_size=8,
        patch_size=7,
        retrain=True,
        device=torch.device("cpu"),
    )

    assert out_json.exists()
    assert "3dcnn" in report["models"]
    assert "vit_hybrid" in report["models"]
    assert report["models"]["3dcnn"]["architecture"] == "SpatialSpectral3DCNN"
    assert report["models"]["vit_hybrid"]["architecture"] == "Hybrid3DCNNViT"
    assert report["models"]["vit_hybrid"]["avg_inference_ms_per_sample"] >= 0.0

    attn = report["vit_spectral_attention"]
    assert len(attn["component_labels"]) == depth
    assert len(attn["healthy_attention_weights"]) == depth
    assert len(attn["blight_attention_weights"]) == depth
    assert np.isclose(sum(attn["healthy_attention_weights"]), 1.0, atol=1e-3)
    assert np.isclose(sum(attn["blight_attention_weights"]), 1.0, atol=1e-3)
    assert len(attn["top_blight_components"]) == 5
