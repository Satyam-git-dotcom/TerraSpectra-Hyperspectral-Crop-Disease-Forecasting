"""Unit tests for the Hybrid3DCNNViT (3D-CNN + Vision Transformer) architecture."""

import pytest
import torch
import torch.nn as nn

from src.model_vit import Hybrid3DCNNViT, TransformerEncoderBlock


def test_vit_forward_and_feature_shapes() -> None:
    model = Hybrid3DCNNViT(spectral_depth=16, num_classes=3, embed_dim=64, depth=2, num_heads=4)
    batch_size = 4
    x = torch.randn(batch_size, 1, 16, 9, 9)

    features = model.extract_features(x)
    assert features.shape == (batch_size, 64)

    logits = model(x)
    assert logits.shape == (batch_size, 3)
    assert logits.dtype == torch.float32


def test_vit_predict_proba() -> None:
    model = Hybrid3DCNNViT(spectral_depth=16, num_classes=3)
    x = torch.randn(6, 1, 16, 9, 9)

    probs = model.predict_proba(x)
    assert probs.shape == (6, 3)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()
    assert torch.allclose(probs.sum(dim=-1), torch.ones(6), atol=1e-5)


def test_vit_spectral_attention_weights_and_normalization() -> None:
    model = Hybrid3DCNNViT(spectral_depth=16, num_classes=3, depth=2, num_heads=4)
    model.eval()
    x = torch.randn(3, 1, 16, 9, 9)

    logits, attn_maps = model.forward_with_attention(x)
    assert logits.shape == (3, 3)
    assert len(attn_maps) == 2
    for layer_attn in attn_maps:
        assert layer_attn.shape == (3, 4, 17, 17)
        assert torch.allclose(layer_attn.sum(dim=-1), torch.ones(3, 4, 17), atol=1e-5)

    spectral_attn = model.get_spectral_attention(x)
    assert spectral_attn.shape == (3, 4, 16)
    assert (spectral_attn >= 0.0).all()
    assert torch.allclose(spectral_attn.sum(dim=-1), torch.ones(3, 4), atol=1e-5)


def test_vit_backpropagation_and_gradients() -> None:
    model = Hybrid3DCNNViT(spectral_depth=16, num_classes=3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(8, 1, 16, 9, 9)
    targets = torch.tensor([0, 1, 2, 1, 0, 2, 1, 1], dtype=torch.long)

    logits = model(x)
    loss = criterion(logits, targets)
    assert torch.isfinite(loss)

    optimizer.zero_grad()
    loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parameter {name} has no gradient"
            assert torch.isfinite(param.grad).all(), f"Parameter {name} has NaN/Inf gradient"


def test_vit_parameter_count_and_compactness() -> None:
    model = Hybrid3DCNNViT(spectral_depth=16, num_classes=3)
    param_count = model.count_parameters()
    # Compact edge-ready footprint (< 300k params)
    assert 50_000 < param_count < 300_000


def test_vit_input_and_config_validation() -> None:
    with pytest.raises(ValueError, match="divisible by num_heads"):
        TransformerEncoderBlock(embed_dim=64, num_heads=5)

    with pytest.raises(ValueError, match="must be even"):
        Hybrid3DCNNViT(embed_dim=63, num_heads=3)

    model = Hybrid3DCNNViT(spectral_depth=16, num_classes=3)
    with pytest.raises(ValueError, match="Expected 5D tensor"):
        model(torch.randn(2, 16, 9, 9))

    with pytest.raises(ValueError, match="Expected spectral depth 16"):
        model(torch.randn(2, 1, 8, 9, 9))
