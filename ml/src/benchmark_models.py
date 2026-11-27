"""Comparative benchmark and ViT spectral attention profiling for TerraSpectra."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import (
    DEFAULT_HDF5_PATH,
    DEFAULT_MODEL_BENCHMARK_PATH,
    DEFAULT_MODEL_CHECKPOINT,
    DEFAULT_PCA_ARRAY_PATH,
    DEFAULT_VIT_CHECKPOINT,
)
from src.dataset import create_train_val_loaders
from src.loader import load_cube
from src.model_vit import Hybrid3DCNNViT
from src.pca import run_pca_pipeline
from src.train import (
    compute_class_weights,
    evaluate,
    get_device,
    load_model_checkpoint,
    train_model,
)


def measure_inference_latency_ms(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    max_batches: int = 10,
) -> float:
    """Measure average forward inference latency in milliseconds per sample."""
    model.eval()
    total_samples = 0
    total_elapsed_s = 0.0

    # Warm up once on the first batch to stabilize allocator/kernels
    first_batch = next(iter(val_loader), None)
    if first_batch is None:
        return 0.0
    with torch.no_grad():
        _ = model(first_batch[0].to(device))

    with torch.no_grad():
        for batch_idx, (x, _) in enumerate(val_loader):
            if batch_idx >= max_batches:
                break
            x = x.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elif device.type == "mps":
                torch.mps.synchronize()

            start = time.perf_counter()
            _ = model(x)

            if device.type == "cuda":
                torch.cuda.synchronize()
            elif device.type == "mps":
                torch.mps.synchronize()

            total_elapsed_s += time.perf_counter() - start
            total_samples += len(x)

    if total_samples == 0:
        return 0.0
    return round((total_elapsed_s * 1000.0) / total_samples, 4)


@torch.no_grad()
def extract_spectral_attention_profile(
    vit_model: Hybrid3DCNNViT,
    val_loader: DataLoader,
    device: torch.device,
    healthy_class_idx: int = 1,
    blight_class_idx: int = 2,
) -> dict[str, Any]:
    """Compute head-averaged spectral component attention weights for healthy vs blight crops."""
    vit_model.eval()
    spectral_depth = vit_model.spectral_depth

    healthy_sum = np.zeros(spectral_depth, dtype=np.float64)
    blight_sum = np.zeros(spectral_depth, dtype=np.float64)
    healthy_count = 0
    blight_count = 0

    for x, y in val_loader:
        x_dev = x.to(device)
        # Shape: (B, num_heads, spectral_depth) -> average over heads -> (B, spectral_depth)
        attn = vit_model.get_spectral_attention(x_dev).mean(dim=1).cpu().numpy()
        y_np = y.numpy()

        healthy_mask = y_np == healthy_class_idx
        if np.any(healthy_mask):
            healthy_sum += attn[healthy_mask].sum(axis=0)
            healthy_count += int(np.sum(healthy_mask))

        blight_mask = y_np == blight_class_idx
        if np.any(blight_mask):
            blight_sum += attn[blight_mask].sum(axis=0)
            blight_count += int(np.sum(blight_mask))

    healthy_weights = (
        (healthy_sum / healthy_count)
        if healthy_count > 0
        else np.full(spectral_depth, 1.0 / spectral_depth)
    )
    blight_weights = (
        (blight_sum / blight_count)
        if blight_count > 0
        else np.full(spectral_depth, 1.0 / spectral_depth)
    )

    delta = blight_weights - healthy_weights
    component_names = [f"PC{i + 1}" for i in range(spectral_depth)]
    top_blight_indices = np.argsort(blight_weights)[::-1][:5]

    return {
        "component_labels": component_names,
        "healthy_sample_count": healthy_count,
        "blight_sample_count": blight_count,
        "healthy_attention_weights": [round(float(v), 5) for v in healthy_weights],
        "blight_attention_weights": [round(float(v), 5) for v in blight_weights],
        "blight_minus_healthy_shift": [round(float(v), 5) for v in delta],
        "top_blight_components": [
            {
                "component": component_names[int(idx)],
                "weight": round(float(blight_weights[int(idx)]), 5),
                "shift_vs_healthy": round(float(delta[int(idx)]), 5),
            }
            for idx in top_blight_indices
        ],
    }


def evaluate_checkpoint_entry(
    checkpoint_path: Path,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a checkpoint and evaluate metrics + inference latency on the shared val loader."""
    model, ckpt = load_model_checkpoint(checkpoint_path=checkpoint_path, device=device)
    metrics = evaluate(model=model, loader=val_loader, criterion=criterion, device=device)
    latency_ms = measure_inference_latency_ms(model=model, val_loader=val_loader, device=device)
    size_kb = round(checkpoint_path.stat().st_size / 1024.0, 2)

    entry = {
        "model_type": ckpt.get("model_type", "3dcnn"),
        "architecture": model.__class__.__name__,
        "checkpoint": checkpoint_path.name,
        "checkpoint_epoch": int(ckpt["epoch"]),
        "checkpoint_size_kb": size_kb,
        "total_parameters": int(model.count_parameters()),
        "avg_inference_ms_per_sample": latency_ms,
        **asdict(metrics),
    }
    return model, entry


def run_model_benchmark(
    cube: np.ndarray,
    labels: np.ndarray,
    cnn_checkpoint: Path = DEFAULT_MODEL_CHECKPOINT,
    vit_checkpoint: Path = DEFAULT_VIT_CHECKPOINT,
    output_path: Path = DEFAULT_MODEL_BENCHMARK_PATH,
    epochs: int = 5,
    batch_size: int = 32,
    patch_size: int = 9,
    retrain: bool = False,
    device: torch.device | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Train (if needed) and benchmark 3D-CNN vs Hybrid 3D-CNN + ViT on identical splits."""
    selected_device = device or get_device()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if retrain or not cnn_checkpoint.exists():
        train_model(
            cube=cube,
            labels=labels,
            epochs=epochs,
            batch_size=batch_size,
            patch_size=patch_size,
            checkpoint_path=cnn_checkpoint,
            device=selected_device,
            seed=seed,
            model_type="3dcnn",
        )

    if retrain or not vit_checkpoint.exists():
        train_model(
            cube=cube,
            labels=labels,
            epochs=epochs,
            batch_size=batch_size,
            patch_size=patch_size,
            checkpoint_path=vit_checkpoint,
            device=selected_device,
            seed=seed,
            model_type="vit_hybrid",
        )

    _, val_loader, class_dist = create_train_val_loaders(
        cube=cube,
        labels=labels,
        patch_size=patch_size,
        batch_size=batch_size,
        train_ratio=0.8,
        seed=seed,
    )
    num_classes = len(np.unique(labels))
    class_weights = compute_class_weights(labels, num_classes=num_classes).to(selected_device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    _, cnn_entry = evaluate_checkpoint_entry(
        checkpoint_path=cnn_checkpoint,
        val_loader=val_loader,
        criterion=criterion,
        device=selected_device,
    )
    vit_model, vit_entry = evaluate_checkpoint_entry(
        checkpoint_path=vit_checkpoint,
        val_loader=val_loader,
        criterion=criterion,
        device=selected_device,
    )

    if not isinstance(vit_model, Hybrid3DCNNViT):
        raise TypeError(f"Expected Hybrid3DCNNViT for ViT checkpoint, got {type(vit_model)}")

    attention_profile = extract_spectral_attention_profile(
        vit_model=vit_model,
        val_loader=val_loader,
        device=selected_device,
    )

    comparison = {
        "accuracy_delta": round(vit_entry["accuracy"] - cnn_entry["accuracy"], 4),
        "blight_f1_delta": round(vit_entry["blight_f1"] - cnn_entry["blight_f1"], 4),
        "blight_recall_delta": round(
            vit_entry["blight_recall"] - cnn_entry["blight_recall"], 4
        ),
        "parameter_overhead": vit_entry["total_parameters"] - cnn_entry["total_parameters"],
        "winner_by_blight_f1": (
            "vit_hybrid"
            if vit_entry["blight_f1"] >= cnn_entry["blight_f1"]
            else "3dcnn"
        ),
    }

    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": str(selected_device),
        "validation_samples": len(val_loader.dataset),
        "class_distribution": class_dist,
        "models": {
            "3dcnn": cnn_entry,
            "vit_hybrid": vit_entry,
        },
        "comparison": comparison,
        "vit_spectral_attention": attention_profile,
    }
    output_path.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark 3D-CNN vs Hybrid 3D-CNN + ViT")
    parser.add_argument("--epochs", type=int, default=5, help="Epochs if training is needed")
    parser.add_argument("--retrain", action="store_true", help="Force retrain both models")
    args = parser.parse_args()

    if not DEFAULT_PCA_ARRAY_PATH.exists():
        run_pca_pipeline()

    pca_cube = np.load(DEFAULT_PCA_ARRAY_PATH)
    raw_cube = load_cube(DEFAULT_HDF5_PATH)
    if raw_cube.labels is None:
        raise ValueError("Ground truth labels missing from dataset.")

    benchmark_report = run_model_benchmark(
        cube=pca_cube,
        labels=raw_cube.labels,
        epochs=args.epochs,
        retrain=args.retrain,
    )

    print("\n=== Model Benchmark Summary ===")
    for key, stats in benchmark_report["models"].items():
        print(
            f"  {key:10s} | Params: {stats['total_parameters']:7,} | "
            f"Acc: {stats['accuracy']:.2%} | Blight F1: {stats['blight_f1']:.4f} "
            f"(Rec: {stats['blight_recall']:.2%}) | Latency: {stats['avg_inference_ms_per_sample']:.4f} ms/sample"
        )
    print("\nTop ViT Attention Components for Early Blight:")
    for item in benchmark_report["vit_spectral_attention"]["top_blight_components"]:
        print(
            f"  {item['component']:4s}: weight={item['weight']:.4f} (shift vs healthy: {item['shift_vs_healthy']:+.4f})"
        )
    print(f"\nBenchmark saved to: {DEFAULT_MODEL_BENCHMARK_PATH}")
