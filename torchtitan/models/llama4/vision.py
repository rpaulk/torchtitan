# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Llama 4 vision tower: ViT, pixel-shuffle adapter and the projector to text dim."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import torch_remat as remat
from torch import nn

from torchtitan.models.base.module import Module, ModuleDict
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import LayerNorm
from torchtitan.models.common.rope import ComplexVisionRoPE


def pixel_shuffle(x: torch.Tensor, ratio: float) -> torch.Tensor:
    """``(N, side**2, C)`` patches to ``(N, (side*ratio)**2, C/ratio**2)``, as HF."""
    n, num_patches, channels = x.shape
    side = int(num_patches**0.5)
    x = x.reshape(n, side, int(side * ratio), int(channels / ratio))
    x = x.permute(0, 2, 1, 3).contiguous()
    x = x.view(n, int(side * ratio), int(side * ratio), int(channels / ratio**2))
    return x.permute(0, 2, 1, 3).contiguous().view(n, -1, x.shape[-1])


class Llama4VisionAttention(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        n_heads: int
        wq: Linear.Config
        wk: Linear.Config
        wv: Linear.Config
        wo: Linear.Config
        rope: ComplexVisionRoPE.Config

    def __init__(self, config: Config):
        super().__init__()
        self.n_heads = config.n_heads
        self.wq = config.wq.build()
        self.wk = config.wk.build()
        self.wv = config.wv.build()
        self.wo = config.wo.build()
        self.rope = config.rope.build()

    def forward(self, x_NLD: torch.Tensor, positions_P2: torch.Tensor) -> torch.Tensor:
        n, length, _ = x_NLD.shape
        q, k, v = (
            w(x_NLD).view(n * length, self.n_heads, -1)
            for w in (self.wq, self.wk, self.wv)
        )
        q, k = self.rope(q, k, positions_P2)
        q, k, v = (t.view(n, length, self.n_heads, -1).transpose(1, 2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v)
        return self.wo(out.transpose(1, 2).reshape(n, length, -1))


class Llama4VisionBlock(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        attention: Llama4VisionAttention.Config
        fc1: Linear.Config
        fc2: Linear.Config
        attention_norm: LayerNorm.Config
        ffn_norm: LayerNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.fc1 = config.fc1.build()
        self.fc2 = config.fc2.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        attn = self.attention(self.attention_norm(x), positions)
        remat.recompute_needs_tensor(attn)
        x = x + attn
        hidden = self.fc1(self.ffn_norm(x))
        remat.recompute_needs_tensor(hidden)
        return x + self.fc2(F.gelu(hidden))


class Llama4VisionEncoder(Module):
    """``(tiles, 3, H, W)`` pixels to ``(tiles, tokens_per_tile, text_dim)``.

    The class token comes last, and is dropped before the pixel shuffle.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        image_size: int
        patch_size: int
        pixel_shuffle_ratio: float
        patch_embedding: Linear.Config
        pre_norm: LayerNorm.Config
        layers: list[Llama4VisionBlock.Config]
        post_norm: LayerNorm.Config
        adapter_fc1: Linear.Config
        adapter_fc2: Linear.Config
        projector: Linear.Config

        @property
        def num_patches(self) -> int:
            return (self.image_size // self.patch_size) ** 2

        def build_flops_estimator(self, encoder: Module) -> Callable:
            """Parameter matmuls and attention for each tile, forward and backward."""
            tokens = self.num_patches + 1
            per_tile = 6 * tokens * sum(p.numel() for p in encoder.parameters())
            per_tile += len(self.layers) * 12 * self.dim * tokens**2

            def estimate(input_dict) -> int:
                pixels = input_dict.get("pixel_values")
                return 0 if pixels is None else per_tile * pixels.shape[0]

            return estimate

    def __init__(self, config: Config):
        super().__init__()
        self.patch_size = config.patch_size
        self.pixel_shuffle_ratio = config.pixel_shuffle_ratio
        self.side = config.image_size // config.patch_size
        self.patch_embedding = config.patch_embedding.build()
        self.class_embedding = nn.Parameter(torch.empty(config.dim))
        self.positional_embedding = nn.Parameter(
            torch.empty(config.num_patches + 1, config.dim)
        )
        self.pre_norm = config.pre_norm.build()
        self.layers = ModuleDict()
        for i, layer in enumerate(config.layers):
            self.layers[str(i)] = layer.build()
        self.post_norm = config.post_norm.build()
        self.adapter_fc1 = config.adapter_fc1.build()
        self.adapter_fc2 = config.adapter_fc2.build()
        self.projector = config.projector.build()

    def _positions(self, device: torch.device) -> torch.Tensor:
        """1-based ``(row, column)`` of each patch; ``(0, 0)`` for the class token."""
        side = torch.arange(1, self.side + 1, device=device)
        grid = torch.cartesian_prod(side, side)
        return torch.cat([grid, grid.new_zeros(1, 2)])

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        pixel_values = pixel_values.to(self.class_embedding.dtype)
        x = F.unfold(pixel_values.float(), self.patch_size, stride=self.patch_size)
        x = self.patch_embedding(x.transpose(1, 2).to(pixel_values.dtype))
        n = x.shape[0]
        cls = self.class_embedding.to(x.dtype).expand(n, 1, -1)
        x = torch.cat([x, cls], dim=1) + self.positional_embedding.to(x.dtype)
        x = self.pre_norm(x)
        positions = self._positions(x.device).repeat(n, 1)
        for layer in self.layers.values():
            x = layer(x, positions)
        x = self.post_norm(x)[:, :-1]
        x = pixel_shuffle(x, self.pixel_shuffle_ratio)
        x = F.gelu(self.adapter_fc2(F.gelu(self.adapter_fc1(x))))
        return self.projector(x)
