# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma 4 vision.

``Gemma4VisionEncoder`` is HF ``Gemma4VisionModel`` (E2B, E4B, 26B-A4B, 31B): patch projection plus 2D
position table, a transformer with axial 2D RoPE, then 3x3 position pooling. ``Gemma4VisionEmbedder`` is
the encoder-free HF ``Gemma4UnifiedVisionEmbedder`` (12B).

Images arrive as the HF image processor emits them: ``pixel_values [N, P, patch_dim]`` and
``pixel_position_ids [N, P, 2]`` with (-1, -1) marking padding. The encoder returns the valid soft
tokens of all images packed as ``[num_soft_tokens, dim]``; the embedder returns ``[N, P, dim]``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.models.base.model import FlopsEstimator
from torchtitan.models.base.module import Module
from torchtitan.models.common.flops import active_parameter_flops_per_token

from torchtitan.models.common.nn_modules import LayerNorm

from .mm_layers import ClippableLinear, linear, rms_norm

# Raw microbatch keys of the images and videos, as the HF processor names them.
_VISION_INPUTS = (
    ("pixel_values", "image_position_ids"),
    ("pixel_values_videos", "video_position_ids"),
)


def valid_patches_per_item(input_dict: Mapping[str, Any]) -> Iterator[torch.Tensor]:
    """Per image or video, the number of non-padding patches."""
    for pixels, ids in _VISION_INPUTS:
        if input_dict.get(pixels) is not None:
            yield (input_dict[ids] != -1).all(dim=-1).sum(dim=-1)


class _PatchEmbedder(Module):
    def __init__(self, patch_size: int, hidden_size: int, table_size: int):
        super().__init__()
        self.input_proj = linear(3 * patch_size**2, hidden_size)
        self.position_embedding_table = nn.Parameter(
            torch.ones(2, table_size, hidden_size)
        )

    def reset_parameters(self) -> None:
        nn.init.ones_(self.position_embedding_table)

    def forward(
        self,
        pixel_values: torch.Tensor,
        positions: torch.Tensor,
        padding: torch.Tensor,
    ) -> torch.Tensor:
        pixel_values = 2 * (pixel_values - 0.5)
        x = self.input_proj(pixel_values.to(self.input_proj.weight.dtype))
        ids = positions.clamp(min=0)
        pos = F.embedding(ids[..., 0], self.position_embedding_table[0]) + F.embedding(
            ids[..., 1], self.position_embedding_table[1]
        )
        return x + torch.where(padding.unsqueeze(-1), 0.0, pos)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope_2d(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """x [B, P, H, D]; the first D/2 channels rotate by the x position, the rest by y."""
    half = x.shape[-1] // 2
    out = [
        part * c.unsqueeze(2) + _rotate_half(part) * s.unsqueeze(2)
        for part, c, s in zip(
            x.split(half, -1), cos.split(half, -1), sin.split(half, -1)
        )
    ]
    return torch.cat(out, dim=-1)


class _Attention(Module):
    def __init__(self, dim: int, n_heads: int, head_dim: int, *, clipped: bool):
        super().__init__()
        self.head_dim = head_dim
        inner = n_heads * head_dim
        self.q_proj = ClippableLinear(dim, inner, clipped=clipped)
        self.k_proj = ClippableLinear(dim, inner, clipped=clipped)
        self.v_proj = ClippableLinear(dim, inner, clipped=clipped)
        self.o_proj = ClippableLinear(inner, dim, clipped=clipped)
        self.q_norm = rms_norm(head_dim)
        self.k_norm = rms_norm(head_dim)
        self.v_norm = rms_norm(head_dim, with_scale=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        shape = (*x.shape[:-1], -1, self.head_dim)
        q = _apply_rope_2d(self.q_norm(self.q_proj(x).view(shape)), cos, sin)
        k = _apply_rope_2d(self.k_norm(self.k_proj(x).view(shape)), cos, sin)
        v = self.v_norm(self.v_proj(x).view(shape))
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=mask,
            scale=1.0,
        )
        return self.o_proj(out.transpose(1, 2).reshape(*x.shape[:-1], -1))


class _MLP(Module):
    def __init__(self, dim: int, hidden_dim: int, *, clipped: bool):
        super().__init__()
        self.gate_proj = ClippableLinear(dim, hidden_dim, clipped=clipped)
        self.up_proj = ClippableLinear(dim, hidden_dim, clipped=clipped)
        self.down_proj = ClippableLinear(hidden_dim, dim, clipped=clipped)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.gelu(self.gate_proj(x), approximate="tanh")
        return self.down_proj(gate * self.up_proj(x))


class _EncoderLayer(Module):
    def __init__(self, config: Gemma4VisionEncoder.Config):
        super().__init__()
        dim, eps = config.dim, config.norm_eps
        self.self_attn = _Attention(
            dim, config.n_heads, config.head_dim, clipped=config.use_clipped_linears
        )
        self.mlp = _MLP(dim, config.hidden_dim, clipped=config.use_clipped_linears)
        self.input_layernorm = rms_norm(dim, eps)
        self.post_attention_layernorm = rms_norm(dim, eps)
        self.pre_feedforward_layernorm = rms_norm(dim, eps)
        self.post_feedforward_layernorm = rms_norm(dim, eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        x = x + self.post_attention_layernorm(
            self.self_attn(self.input_layernorm(x), cos, sin, mask)
        )
        return x + self.post_feedforward_layernorm(
            self.mlp(self.pre_feedforward_layernorm(x))
        )


class _Encoder(Module):
    def __init__(self, config: Gemma4VisionEncoder.Config):
        super().__init__()
        self.layers = nn.ModuleList(
            _EncoderLayer(config) for _ in range(config.n_layers)
        )


class Gemma4VisionEncoder(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        hidden_dim: int
        n_layers: int
        n_heads: int
        head_dim: int
        use_clipped_linears: bool = False
        standardize: bool = False
        patch_size: int = 16
        position_embedding_size: int = 10240
        pooling_kernel_size: int = 3
        rope_theta: float = 100.0
        norm_eps: float = 1e-6

        def build_flops_estimator(self, encoder: Gemma4VisionEncoder) -> FlopsEstimator:
            """Patch projection and layers per valid patch, plus attention among an
            item's valid patches. The position table is a lookup."""
            patch_flops = active_parameter_flops_per_token(
                encoder.patch_embedder.input_proj
            ) + active_parameter_flops_per_token(encoder.encoder.layers)
            # 6 * heads * (qk + v head dims) per query-key pair, per layer.
            pair_flops = self.n_layers * 12 * self.n_heads * self.head_dim

            def estimate(input_dict: Mapping[str, Any]) -> int:
                total = 0
                for valid in valid_patches_per_item(input_dict):
                    total += int(valid.sum()) * patch_flops
                    total += int(valid.square().sum()) * pair_flops
                return total

            return estimate

    def __init__(self, config: Config):
        super().__init__()
        self.pooling_kernel_size = config.pooling_kernel_size
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta
        self.standardize = config.standardize
        self.patch_embedder = _PatchEmbedder(
            config.patch_size, config.dim, config.position_embedding_size
        )
        self.encoder = _Encoder(config)
        if config.standardize:
            self.register_buffer("std_bias", torch.zeros(config.dim))
            self.register_buffer("std_scale", torch.ones(config.dim))

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if self.standardize:
            self.std_bias.zero_()
            self.std_scale.fill_(1.0)

    def _rope(
        self, positions: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        spatial = self.head_dim // 2
        exponent = (
            torch.arange(0, spatial, 2, dtype=torch.float32, device=positions.device)
            / spatial
        )
        # HF computes inv_freq once on CPU; do the same so the bits match.
        inv_freq = (1.0 / (self.rope_theta ** exponent.cpu())).to(positions.device)
        freqs = positions[..., None].float() * inv_freq
        out = []
        for f in (freqs.cos(), freqs.sin()):
            x, y = f[:, :, 0], f[:, :, 1]
            out.append(torch.cat([x, x, y, y], dim=-1).to(dtype))
        return out[0], out[1]

    def _pool(
        self, x: torch.Tensor, positions: torch.Tensor, length: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k = int((x.shape[1] // length) ** 0.5)
        if k * k * length != x.shape[1]:
            raise ValueError(f"cannot pool {x.shape[1]} patches to {length} tokens")
        ids = positions.clamp(min=0)
        max_x = ids[..., 0].max(dim=-1, keepdim=True)[0] + 1
        cells = torch.div(ids, k, rounding_mode="floor")
        cells = cells[..., 0] + (max_x // k) * cells[..., 1]
        weights = F.one_hot(cells.long(), length).float() / (k * k)
        pooled = weights.transpose(1, 2) @ x.float()
        valid = torch.logical_not((weights == 0).all(dim=1))
        return pooled.to(x.dtype), valid

    def forward(
        self, pixel_values: torch.Tensor, pixel_position_ids: torch.Tensor
    ) -> torch.Tensor:
        length = pixel_values.shape[-2] // self.pooling_kernel_size**2
        padding = (pixel_position_ids == -1).all(dim=-1)
        x = self.patch_embedder(pixel_values, pixel_position_ids, padding)
        dtype = x.dtype
        cos, sin = self._rope(pixel_position_ids, dtype)
        # As HF: no mask at all without padding, else padded patches are not keys.
        mask = None
        if padding.any():
            mask = (~padding)[:, None, None, :].expand(-1, 1, x.shape[1], -1)
        for layer in self.encoder.layers:
            x = layer(x, cos, sin, mask)
        x = x.masked_fill(padding.unsqueeze(-1), 0.0)
        x, valid = self._pool(x, pixel_position_ids, length)
        # HF's pooler scales by sqrt(hidden size) in fp32.
        x = (x.float() * x.shape[-1] ** 0.5)[valid]
        if self.standardize:
            x = (x - self.std_bias.float()) * self.std_scale.float()
        return x.to(dtype)


class Gemma4VisionEmbedder(Module):
    """Encoder-free 12B vision: LayerNorm, Linear, LayerNorm, + 2D positions, LayerNorm."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        patch_dim: int = 6912  # 48x48x3
        position_embedding_size: int = 1120

        def build_flops_estimator(
            self, encoder: Gemma4VisionEmbedder
        ) -> FlopsEstimator:
            """Norms and projection per valid patch; the position table is a lookup."""
            patch_flops = sum(
                active_parameter_flops_per_token(module)
                for module in (
                    encoder.patch_ln1,
                    encoder.patch_dense,
                    encoder.patch_ln2,
                    encoder.pos_norm,
                )
            )

            def estimate(input_dict: Mapping[str, Any]) -> int:
                return patch_flops * sum(
                    int(valid.sum()) for valid in valid_patches_per_item(input_dict)
                )

            return estimate

    def __init__(self, config: Config):
        super().__init__()
        self.patch_ln1 = LayerNorm.Config(normalized_shape=config.patch_dim).build()
        self.patch_dense = linear(config.patch_dim, config.dim, bias=True)
        self.patch_ln2 = LayerNorm.Config(normalized_shape=config.dim).build()
        self.pos_embedding = nn.Parameter(
            torch.zeros(config.position_embedding_size, 2, config.dim)
        )
        self.pos_norm = LayerNorm.Config(normalized_shape=config.dim).build()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.pos_embedding)

    def forward(
        self, pixel_values: torch.Tensor, pixel_position_ids: torch.Tensor
    ) -> torch.Tensor:
        x = pixel_values.to(self.patch_dense.weight.dtype)
        x = self.patch_ln2(self.patch_dense(self.patch_ln1(x)))
        ids = pixel_position_ids.clamp(min=0).long()
        valid = (pixel_position_ids != -1).to(self.pos_embedding.dtype).unsqueeze(-1)
        axes = torch.arange(2, device=pixel_position_ids.device)
        x = self.pos_norm(x + (self.pos_embedding[ids, axes] * valid).sum(-2))
        # Padding stays: HF also projects it and strips it afterwards, and the bf16
        # GEMM result depends on the shape.
        return x
