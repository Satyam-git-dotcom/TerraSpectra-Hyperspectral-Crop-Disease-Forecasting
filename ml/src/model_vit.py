"""Hybrid 3D-CNN + Vision Transformer (ViT) for spatial-spectral crop disease forecasting."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model_3dcnn import ConvBlock3D


class TransformerEncoderBlock(nn.Module):
    """Pre-LN Transformer Encoder block with Multi-Head Self-Attention and GELU MLP."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 2.0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop_path = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply self-attention and feed-forward residual blocks.

        Args:
            x: Token sequence tensor of shape (Batch, SeqLen, EmbedDim).
            return_attention: When True, returns per-head attention weights
                of shape (Batch, NumHeads, SeqLen, SeqLen).
        """
        normed = self.norm1(x)
        attn_out, attn_weights = self.attn(
            normed,
            normed,
            normed,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        x = x + self.drop_path(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class Hybrid3DCNNViT(nn.Module):
    """Hybrid 3D-CNN + Vision Transformer capturing local canopy texture and
    long-range cross-wavelength spectral dependencies.

    Input tensor shape:
        (Batch, Channels=1, Depth=spectral_depth, Height=patch_h, Width=patch_w)
    Default expected input:
        (Batch, 1, 16, 9, 9)

    Output:
        Logits of shape (Batch, num_classes)
        Classes: 0 = Bare Soil/Road, 1 = Healthy Crop, 2 = Pre-Visual Blight
    """

    def __init__(
        self,
        in_channels: int = 1,
        spectral_depth: int = 16,
        num_classes: int = 3,
        embed_dim: int = 64,
        depth: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if embed_dim % 2 != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be even for avg+max pooling fusion")
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )

        self.spectral_depth = spectral_depth
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        # 3D Spatial-Spectral Stem preserving spectral_depth while fusing 5x5 spatial context
        stem_out_channels = embed_dim // 2
        self.stem = nn.Sequential(
            ConvBlock3D(
                in_channels=in_channels,
                out_channels=32,
                kernel_size=(3, 3, 3),
                padding=(1, 1, 1),
            ),
            ConvBlock3D(
                in_channels=32,
                out_channels=stem_out_channels,
                kernel_size=(3, 3, 3),
                padding=(1, 1, 1),
            ),
        )

        # Learnable [CLS] summary token and 1D spectral positional embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, spectral_depth + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        # Transformer Encoder stack across spectral tokens
        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

        # Classification head on normalized [CLS] representation
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

        self._init_parameters()

    def _init_parameters(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def _validate_input(self, x: torch.Tensor) -> None:
        if x.ndim != 5:
            raise ValueError(f"Expected 5D tensor (B, 1, D, H, W), got shape {x.shape}")
        if x.shape[2] != self.spectral_depth:
            raise ValueError(
                f"Expected spectral depth {self.spectral_depth}, got {x.shape[2]}"
            )

    def _tokenize_cube(self, x: torch.Tensor) -> torch.Tensor:
        """Convert 5D volumetric patch into (Batch, 1 + spectral_depth, embed_dim) tokens."""
        self._validate_input(x)
        h = self.stem(x)  # (B, embed_dim // 2, D, H, W)

        # Collapse spatial plane per spectral slice via dual avg+max pooling
        spatial_avg = F.adaptive_avg_pool3d(h, (self.spectral_depth, 1, 1)).flatten(3).squeeze(-1)
        spatial_max = F.adaptive_max_pool3d(h, (self.spectral_depth, 1, 1)).flatten(3).squeeze(-1)
        spectral_tokens = torch.cat([spatial_avg, spatial_max], dim=1)  # (B, embed_dim, D)
        spectral_tokens = spectral_tokens.transpose(1, 2)  # (B, D, embed_dim)

        batch_size = x.shape[0]
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls_tokens, spectral_tokens], dim=1)  # (B, 1 + D, embed_dim)
        return self.pos_drop(tokens + self.pos_embed)

    def _encode_tokens(
        self,
        tokens: torch.Tensor,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        attn_maps: list[torch.Tensor] = []
        x = tokens
        for block in self.blocks:
            x, attn = block(x, return_attention=return_attention)
            if return_attention and attn is not None:
                attn_maps.append(attn)
        x = self.norm(x)
        return x[:, 0], attn_maps

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract normalized [CLS] embedding vector of shape (Batch, embed_dim)."""
        tokens = self._tokenize_cube(x)
        cls_rep, _ = self._encode_tokens(tokens, return_attention=False)
        return cls_rep

    def forward_with_attention(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run forward pass and return logits alongside per-layer attention matrices."""
        tokens = self._tokenize_cube(x)
        cls_rep, attn_maps = self._encode_tokens(tokens, return_attention=True)
        logits = self.classifier(cls_rep)
        return logits, attn_maps

    @torch.no_grad()
    def get_spectral_attention(
        self,
        x: torch.Tensor,
        layer_idx: int = -1,
    ) -> torch.Tensor:
        """Extract normalized [CLS]-to-spectral-token attention weights.

        Returns:
            Tensor of shape (Batch, num_heads, spectral_depth) where each head's
            weights sum to 1.0 across the spectral depth axis.
        """
        was_training = self.training
        self.eval()
        try:
            _, attn_maps = self.forward_with_attention(x)
        finally:
            if was_training:
                self.train()

        # Select target encoder layer and slice [CLS] query (idx 0) -> spectral tokens (1:)
        layer_attn = attn_maps[layer_idx]  # (B, num_heads, 1 + D, 1 + D)
        cls_to_spectral = layer_attn[:, :, 0, 1:]  # (B, num_heads, D)
        denom = cls_to_spectral.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return cls_to_spectral / denom

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute unnormalized class logits."""
        features = self.extract_features(x)
        return self.classifier(features)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Compute calibrated class probabilities via softmax."""
        self.eval()
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)

    def count_parameters(self) -> int:
        """Return total number of trainable model parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = Hybrid3DCNNViT(spectral_depth=16, num_classes=3)
    sample_input = torch.randn(4, 1, 16, 9, 9)
    logits = model(sample_input)
    probs = model.predict_proba(sample_input)
    spectral_attn = model.get_spectral_attention(sample_input)
    print("Hybrid 3D-CNN + Vision Transformer Summary:")
    print(f"  Input Shape: {sample_input.shape}")
    print(f"  Logits Shape: {logits.shape}")
    print(f"  Probs Shape: {probs.shape} (Sum check: {probs.sum(dim=-1)})")
    print(f"  Spectral Attention Shape: {spectral_attn.shape}")
    print(f"  Trainable Parameters: {model.count_parameters():,}")
