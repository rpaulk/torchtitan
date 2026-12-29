# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mistral 3 with images: HF ``Mistral3ForConditionalGeneration`` with a Pixtral tower.

``tokens`` carry one placeholder id per image token; the projected, patch-merged
image features overwrite their embeddings. The text decoder is unchanged (causal
over image tokens too, as in HF). ``pixel_values`` ``[N, 3, H, W]`` and
``image_sizes`` ``[N, 2]`` are what the HF processor emits.

Forward/backward only: no tensor/sequence parallelism, not wired into the data
pipelines.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.module import Module
from torchtitan.models.common.multimodal import MultimodalModel
from torchtitan.models.gemma4.mm_layers import Conv2d, linear

from .flavors import build_model_config
from .model import Mistral3Model
from .state_dict_adapter import Mistral3MultimodalStateDictAdapter


class PixtralRMSNorm(Module):
    """HF PixtralRMSNorm: normalize in fp32, cast back, then multiply by the weight."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        x_f = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x_f.to(x.dtype)


class _Attention(Module):
    def __init__(self, dim: int, n_heads: int, head_dim: int):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, head_dim
        self.q_proj = linear(dim, n_heads * head_dim)
        self.k_proj = linear(dim, n_heads * head_dim)
        self.v_proj = linear(dim, n_heads * head_dim)
        self.o_proj = linear(n_heads * head_dim, dim)

    def forward(
        self,
        x_ND: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        def heads(y: torch.Tensor) -> torch.Tensor:
            return y.view(y.shape[0], self.n_heads, self.head_dim).transpose(0, 1)

        def rotate(y: torch.Tensor) -> torch.Tensor:
            y1, y2 = y.chunk(2, dim=-1)
            return y * cos + torch.cat([-y2, y1], dim=-1) * sin

        q = rotate(heads(self.q_proj(x_ND)))
        k = rotate(heads(self.k_proj(x_ND)))
        v = heads(self.v_proj(x_ND))
        out = F.scaled_dot_product_attention(
            q[None], k[None], v[None], attn_mask=mask, scale=self.head_dim**-0.5
        )[0]
        return self.o_proj(out.transpose(0, 1).reshape(x_ND.shape[0], -1))


class _MLP(Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = linear(dim, hidden_dim)
        self.up_proj = linear(dim, hidden_dim)
        self.down_proj = linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Layer(Module):
    def __init__(self, dim: int, hidden_dim: int, n_heads: int, head_dim: int):
        super().__init__()
        self.attention_norm = PixtralRMSNorm(dim, 1e-5)
        self.attention = _Attention(dim, n_heads, head_dim)
        self.ffn_norm = PixtralRMSNorm(dim, 1e-5)
        self.feed_forward = _MLP(dim, hidden_dim)

    def forward(self, x, cos, sin, mask):
        x = x + self.attention(self.attention_norm(x), cos, sin, mask)
        return x + self.feed_forward(self.ffn_norm(x))


class PixtralVisionEncoder(Module):
    """HF PixtralVisionModel; one patch sequence, images attending only to themselves."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        hidden_dim: int
        n_layers: int
        n_heads: int
        head_dim: int
        patch_size: int
        rope_theta: float
        num_channels: int = 3

    def __init__(self, config: Config):
        super().__init__()
        self.patch_size = config.patch_size
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta
        self.patch_conv = Conv2d(
            config.num_channels,
            config.dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=False,
        )
        self.ln_pre = PixtralRMSNorm(config.dim, 1e-5)
        self.layers = nn.ModuleList(
            _Layer(config.dim, config.hidden_dim, config.n_heads, config.head_dim)
            for _ in range(config.n_layers)
        )

    def _rope(
        self, grids: list[tuple[int, int]], like: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """HF's 2D axial RoPE: ``[1, N, head_dim]`` cos and sin."""
        dim, device = self.head_dim, like.device
        # HF computes the frequencies on the CPU when loading.
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        )
        h_freq = inv_freq[0::2].to(device)
        w_freq = inv_freq[1::2].to(device)
        positions = torch.cat(
            [
                torch.cartesian_prod(
                    torch.arange(h, device=device), torch.arange(w, device=device)
                ).reshape(-1, 2)
                for h, w in grids
            ]
        ).float()
        angles = torch.cat(
            [positions[:, :1] * h_freq, positions[:, 1:] * w_freq], dim=-1
        )
        angles = torch.cat([angles, angles], dim=-1)
        return angles.cos().to(like.dtype)[None], angles.sin().to(like.dtype)[None]

    def forward(
        self, pixel_values: torch.Tensor, image_sizes: torch.Tensor
    ) -> torch.Tensor:
        """``[N_patches, dim]``, images concatenated."""
        grids = [
            (int(h) // self.patch_size, int(w) // self.patch_size)
            for h, w in image_sizes
        ]
        patches = self.patch_conv(pixel_values.to(self.patch_conv.weight.dtype))
        x = torch.cat(
            [p[:, :h, :w].flatten(1).T for p, (h, w) in zip(patches, grids)]
        )
        x = self.ln_pre(x)
        cos, sin = self._rope(grids, x)
        # As HF: an additive mask with one zero block per image.
        mask = torch.full(
            (x.shape[0], x.shape[0]),
            torch.finfo(x.dtype).min,
            dtype=x.dtype,
            device=x.device,
        )
        start = 0
        for h, w in grids:
            mask[start : start + h * w, start : start + h * w] = 0
            start += h * w
        for layer in self.layers:
            x = layer(x, cos, sin, mask[None, None])
        return x


class _PatchMerger(Module):
    def __init__(self, dim: int, merge_size: int):
        super().__init__()
        self.merge_size = merge_size
        self.merging_layer = linear(dim * merge_size**2, dim)

    def forward(
        self, x: torch.Tensor, grids: list[tuple[int, int]]
    ) -> torch.Tensor:
        d, k = x.shape[-1], self.merge_size
        out = []
        for image, (h, w) in zip(x.split([h * w for h, w in grids]), grids):
            grid = image.view(h, w, d).permute(2, 0, 1).unsqueeze(0)
            grid = F.unfold(grid, kernel_size=k, stride=k)
            out.append(grid.view(d * k**2, -1).t())
        return self.merging_layer(torch.cat(out))


class PixtralProjector(Module):
    """HF Mistral3MultiModalProjector: norm, patch merge, two-layer GELU MLP."""

    def __init__(
        self, vision_dim: int, dim: int, *, patch_size: int, merge_size: int, eps: float
    ):
        super().__init__()
        self.patch_size = patch_size
        self.norm = PixtralRMSNorm(vision_dim, eps)
        self.patch_merger = _PatchMerger(vision_dim, merge_size)
        self.linear_1 = linear(vision_dim, dim)
        self.linear_2 = linear(dim, dim)

    def forward(self, x: torch.Tensor, image_sizes: torch.Tensor) -> torch.Tensor:
        grids = [
            (int(h) // self.patch_size, int(w) // self.patch_size)
            for h, w in image_sizes
        ]
        x = self.patch_merger(self.norm(x), grids)
        return self.linear_2(F.gelu(self.linear_1(x)))


class Mistral3MultimodalModel(Mistral3Model, MultimodalModel):
    state_dict_adapter_cls = Mistral3MultimodalStateDictAdapter
    multimodal_encoder_fqns = ("vision_encoder",)

    @dataclass(kw_only=True, slots=True)
    class Config(Mistral3Model.Config, MultimodalModel.Config):
        vision_encoder: PixtralVisionEncoder.Config
        vision_dim: int
        spatial_merge_size: int
        projector_eps: float
        image_token_id: int

    def __init__(self, config: Config):
        super().__init__(config)
        self.image_token_id = config.image_token_id
        self.vision_encoder = config.vision_encoder.build()
        self.vision_projector = PixtralProjector(
            config.vision_dim,
            config.dim,
            patch_size=config.vision_encoder.patch_size,
            merge_size=config.spatial_merge_size,
            eps=config.projector_eps,
        )

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: Any = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_sizes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = tokens.reshape(-1)
        if positions is None:
            positions = torch.arange(tokens.shape[0], device=tokens.device)
        h = self.tok_embeddings(tokens)
        slots = tokens == self.image_token_id
        if pixel_values is not None:
            features = self.vision_projector(
                self.vision_encoder(pixel_values, image_sizes), image_sizes
            )
            if int(slots.sum()) != features.shape[0]:
                raise ValueError(
                    f"{features.shape[0]} image features for {int(slots.sum())} "
                    "placeholder tokens"
                )
            h = h.masked_scatter(slots.unsqueeze(-1), features.to(h.dtype))
        elif slots.any():
            raise ValueError("image placeholders without pixel_values")
        if attention_metadata is None:
            attention_metadata = self._get_attention_metadata(positions.reshape(-1))
        return self.forward_embeddings(
            h,
            positions,
            attention_metadata,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
        )


def build_multimodal_config(
    flavor: str,
    *,
    hf_assets_path: str,
    seq_len: int | None = None,
    parallelism: ParallelismConfig | None = None,
    attn_backend: str = "flex",
) -> Mistral3MultimodalModel.Config:
    """The text flavor plus the vision tower of the checkpoint's config.json."""
    parallelism = parallelism or ParallelismConfig()
    if parallelism.tensor_parallel_degree > 1:
        raise ValueError("Mistral 3 multimodal does not support TP")
    text = build_model_config(
        flavor,
        parallelism=parallelism,
        seq_len=seq_len,
        attn_backend=attn_backend,
        hf_assets_path=hf_assets_path,
    )
    with open(Path(hf_assets_path) / "config.json") as f:
        hf = json.load(f)
    vision = hf["vision_config"]
    if vision.get("model_type") != "pixtral" or hf["projector_hidden_act"] != "gelu":
        raise ValueError("Mistral 3 multimodal needs a Pixtral tower and a GELU")
    if hf.get("vision_feature_layer", -1) != -1 or hf.get("multimodal_projector_bias"):
        raise ValueError("Mistral 3 multimodal: last layer, bias-free projector only")
    rope = vision.get("rope_parameters") or {}
    encoder = PixtralVisionEncoder.Config(
        dim=vision["hidden_size"],
        hidden_dim=vision["intermediate_size"],
        n_layers=vision["num_hidden_layers"],
        n_heads=vision["num_attention_heads"],
        head_dim=vision.get("head_dim")
        or vision["hidden_size"] // vision["num_attention_heads"],
        patch_size=vision["patch_size"],
        rope_theta=rope.get("rope_theta") or vision.get("rope_theta", 10000.0),
        num_channels=vision.get("num_channels", 3),
    )
    fields = {f: getattr(text, f) for f in text.__dataclass_fields__ if f != "_owner"}
    return Mistral3MultimodalModel.Config(
        **fields,
        vision_encoder=encoder,
        vision_dim=vision["hidden_size"],
        spatial_merge_size=hf["spatial_merge_size"],
        projector_eps=text.norm.eps,
        image_token_id=hf["image_token_index"],
    )
