# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma 4 audio encoder (E2B, E4B): HF ``Gemma4AudioModel``.

Convolutional subsampling of log-mel frames by 4, Conformer layers with chunked local attention
(relative positions, tanh-capped logits, eager fp32 as in HF), and an output projection.
12B has no audio encoder: raw waveform frames go straight to the projector.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.models.base.model import FlopsEstimator
from torchtitan.models.base.module import Module
from torchtitan.models.common.flops import active_parameter_flops_per_token

from torchtitan.models.common.nn_modules import Conv1d, Conv2d

from .mm_layers import BiasFreeLayerNorm, ClippableLinear, linear, rms_norm


class _ConvLayer(Module):
    def __init__(self, in_channels: int, out_channels: int, eps: float):
        super().__init__()
        self.conv = Conv2d.Config(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=False,
        ).build()
        self.norm = BiasFreeLayerNorm(out_channels, eps=eps)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = x * mask[:, None, :, None]
        x = self.conv(x.to(self.conv.weight.dtype))
        x = F.relu(self.norm(x.permute(0, 2, 3, 1))).permute(0, 3, 1, 2).contiguous()
        return x, mask[:, ::2]


class _SubsampleConvProjection(Module):
    def __init__(self, channels: tuple[int, int], dim: int, eps: float):
        super().__init__()
        self.layer0 = _ConvLayer(1, channels[0], eps)
        self.layer1 = _ConvLayer(channels[0], channels[1], eps)
        self.input_proj_linear = linear(channels[0] // 4 * channels[1], dim)

    def forward(
        self, features: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, mask = self.layer0(features.unsqueeze(1), mask)
        x, mask = self.layer1(x, mask)
        x = x.permute(0, 2, 3, 1).contiguous().reshape(x.shape[0], x.shape[2], -1)
        return self.input_proj_linear(x), mask


def _clip(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    bound = min(1e10, torch.finfo(dtype).max)
    return torch.clamp(x, -bound, bound)


class _FeedForward(Module):
    def __init__(self, config: Gemma4AudioEncoder.Config):
        super().__init__()
        dim, clipped = config.dim, config.use_clipped_linears
        self.ffw_layer_1 = ClippableLinear(dim, dim * 4, clipped=clipped)
        self.ffw_layer_2 = ClippableLinear(dim * 4, dim, clipped=clipped)
        self.pre_layer_norm = rms_norm(dim)
        self.post_layer_norm = rms_norm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pre_layer_norm(_clip(x, x.dtype))
        h = self.ffw_layer_2(F.silu(self.ffw_layer_1(h)))
        h = self.post_layer_norm(_clip(h, x.dtype))
        return h * 0.5 + x


class _Attention(Module):
    """Each chunk of ``chunk_size`` queries sees itself and the ``context_left - 1`` frames before it."""

    def __init__(self, config: Gemma4AudioEncoder.Config):
        super().__init__()
        dim, clipped = config.dim, config.use_clipped_linears
        self.n_heads = config.n_heads
        self.head_dim = dim // config.n_heads
        self.q_scale = (self.head_dim**-0.5) / math.log(2)
        self.k_scale = math.log(1 + math.e) / math.log(2)
        self.chunk_size = config.chunk_size
        self.past = config.context_left - 1
        self.context_size = self.chunk_size + self.past
        self.logit_cap = config.logit_cap
        self.q_proj = ClippableLinear(dim, dim, clipped=clipped)
        self.k_proj = ClippableLinear(dim, dim, clipped=clipped)
        self.v_proj = ClippableLinear(dim, dim, clipped=clipped)
        self.post = ClippableLinear(dim, dim, clipped=clipped)
        self.relative_k_proj = linear(dim, dim)
        self.per_dim_scale = nn.Parameter(torch.zeros(self.head_dim))

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.per_dim_scale)

    def _context(self, x: torch.Tensor) -> torch.Tensor:
        """[B, T, H, D] -> [B, blocks, context_size, H, D]"""
        x = F.pad(x, (0, 0, 0, 0, self.past, self.chunk_size - 1))
        x = x.unfold(1, self.context_size, self.chunk_size)
        return torch.movedim(x, -1, 2).contiguous()

    def _rel_shift(self, x: torch.Tensor) -> torch.Tensor:
        b, h, n, c, length = x.shape
        x = F.pad(x, (0, self.context_size + 1 - length))
        x = x.view(b, h, n, c * (self.context_size + 1))[..., : c * self.context_size]
        return x.view(b, h, n, c, self.context_size)

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, masked: torch.Tensor
    ) -> torch.Tensor:
        b, t, _ = x.shape
        shape = (b, t, self.n_heads, self.head_dim)
        q = self.q_proj(x).float().view(shape)
        k = self.k_proj(x).float().view(shape)
        v = self.v_proj(x).float().view(shape)
        q = q * self.q_scale * F.softplus(self.per_dim_scale)
        k = k * self.k_scale

        n_blocks = (t + self.chunk_size - 1) // self.chunk_size
        padded = n_blocks * self.chunk_size
        q = F.pad(q, (0, 0, 0, 0, 0, padded - t))
        q = q.reshape(b, n_blocks, self.chunk_size, self.n_heads, self.head_dim)
        k, v = self._context(k), self._context(v)

        rel = self.relative_k_proj(positions).view(-1, self.n_heads, self.head_dim)
        rel = rel.to(q.dtype)
        queries = q.permute(0, 3, 1, 2, 4)
        ac = queries @ k.permute(0, 3, 1, 4, 2)
        bd = queries.reshape(b, self.n_heads, -1, self.head_dim) @ rel.permute(1, 2, 0)
        bd = self._rel_shift(bd.reshape(b, self.n_heads, n_blocks, self.chunk_size, -1))
        # HF divides by a device tensor; a Python scalar divide rounds differently.
        cap = torch.tensor(self.logit_cap, device=x.device)
        weights = torch.tanh((ac + bd) / cap) * cap
        weights = weights.masked_fill(masked, -1e9)
        weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(v.dtype)
        out = weights @ v.permute(0, 3, 1, 2, 4)
        out = out.permute(0, 2, 3, 1, 4).reshape(b, padded, -1)[:, :t].contiguous()
        return self.post(out.to(x.dtype))


class _LightConv1d(Module):
    def __init__(self, config: Gemma4AudioEncoder.Config):
        super().__init__()
        dim, clipped = config.dim, config.use_clipped_linears
        self.linear_start = ClippableLinear(dim, dim * 2, clipped=clipped)
        self.linear_end = ClippableLinear(dim, dim, clipped=clipped)
        self.depthwise_conv1d = Conv1d.Config(
            in_channels=dim,
            out_channels=dim,
            kernel_size=config.conv_kernel_size,
            groups=dim,
            bias=False,
        ).build()
        self.pre_layer_norm = rms_norm(dim, config.norm_eps)
        self.conv_norm = rms_norm(dim, config.norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.glu(self.linear_start(self.pre_layer_norm(x)), dim=-1)
        left = self.depthwise_conv1d.kernel_size[0] - 1
        h = self.depthwise_conv1d(F.pad(h.transpose(1, 2), (left, 0))).transpose(1, 2)
        h = self.conv_norm(_clip(h, h.dtype))
        return self.linear_end(F.silu(h)) + x


class _Layer(Module):
    def __init__(self, config: Gemma4AudioEncoder.Config):
        super().__init__()
        self.feed_forward1 = _FeedForward(config)
        self.feed_forward2 = _FeedForward(config)
        self.self_attn = _Attention(config)
        self.lconv1d = _LightConv1d(config)
        self.norm_pre_attn = rms_norm(config.dim)
        self.norm_post_attn = rms_norm(config.dim)
        self.norm_out = rms_norm(config.dim)

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, masked: torch.Tensor
    ) -> torch.Tensor:
        # HF takes the clip bound from the norm weights' dtype.
        dtype = self.norm_pre_attn.weight.dtype
        x = self.feed_forward1(x)
        h = self.self_attn(self.norm_pre_attn(_clip(x, dtype)), positions, masked)
        x = self.norm_post_attn(_clip(h, dtype)) + x
        x = self.feed_forward2(self.lconv1d(x))
        return self.norm_out(_clip(x, dtype))


class Gemma4AudioEncoder(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int = 1024
        out_dim: int = 1536
        n_layers: int = 12
        n_heads: int = 8
        conv_channels: tuple[int, int] = (128, 32)
        conv_kernel_size: int = 5
        chunk_size: int = 12
        context_left: int = 13
        logit_cap: float = 50.0
        use_clipped_linears: bool = True
        norm_eps: float = 1e-6

        def build_flops_estimator(self, encoder: Gemma4AudioEncoder) -> FlopsEstimator:
            """Over valid frames: the two stride-2 convs at each output position, then
            the layers and output projection per subsampled frame, plus chunked
            attention over ``chunk_size + context_left - 1`` keys per query."""
            sub = encoder.subsample_conv_projection
            conv_flops = [
                6 * layer.conv.weight.numel() for layer in (sub.layer0, sub.layer1)
            ]
            token_flops = sum(
                active_parameter_flops_per_token(module)
                for module in (
                    sub.input_proj_linear,
                    encoder.layers,
                    encoder.output_proj,
                )
            )
            context = self.chunk_size + self.context_left - 1
            # Content logits and values (12 * dim) plus relative-position logits
            # (6 * dim) per query and key, per layer.
            attention_flops = self.n_layers * 18 * self.dim * context

            def estimate(input_dict: Mapping[str, Any]) -> int:
                features = input_dict.get("input_features")
                if features is None:
                    return 0
                mask = input_dict["input_features_mask"].bool()
                mel = features.shape[-1]
                frames0 = int(mask[:, ::2].sum())
                frames1 = int(mask[:, ::2][:, ::2].sum())
                return (
                    frames0 * ((mel + 1) // 2) * conv_flops[0]
                    + frames1 * ((mel + 3) // 4) * conv_flops[1]
                    + frames1 * (token_flops + attention_flops)
                )

            return estimate

    def __init__(self, config: Config):
        super().__init__()
        self.dim = config.dim
        self.chunk_size = config.chunk_size
        self.past = config.context_left - 1
        self.subsample_conv_projection = _SubsampleConvProjection(
            config.conv_channels, config.dim, config.norm_eps
        )
        self.layers = nn.ModuleList(_Layer(config) for _ in range(config.n_layers))
        self.output_proj = linear(config.dim, config.out_dim, bias=True)

    def _rel_positions(self, x: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        increment = math.log(10000.0) / max(half - 1, 1)
        inv = torch.exp(torch.arange(half, dtype=torch.float32) * -increment)
        # HF's from_pretrained casts this buffer to the model dtype, so in a bf16 model
        # the timescales and the sinusoid arguments are rounded to bf16.
        ids = torch.arange((self.chunk_size + self.past) // 2, -1, -1, device=x.device)[
            :, None
        ]
        scaled = ids * inv[None].to(x.device, x.dtype)
        return torch.cat([scaled.sin(), scaled.cos()], dim=-1).to(x.dtype)

    def _blocked_mask(self, valid: torch.Tensor) -> torch.Tensor:
        """``[B, 1, blocks, chunk, context]``, True where a key must not be attended."""
        t = valid.shape[1]
        n_blocks = (t + self.chunk_size - 1) // self.chunk_size
        device = valid.device
        q = torch.arange(n_blocks * self.chunk_size, device=device)
        q = q.view(n_blocks, self.chunk_size, 1)
        offsets = torch.arange(self.chunk_size + self.past, device=device)
        k = q[:, :1] - self.past + offsets
        inside = (k >= 0) & (k < t)
        # HF's sliding window (12, 0): the key is one of the last `past` frames up to q.
        allowed = inside & (q >= k) & (q - k < self.past)
        allowed = allowed[None] & valid[:, k.clamp(0, t - 1)].expand(
            -1, -1, self.chunk_size, -1
        )
        # Rows of padding queries past T are masked entirely.
        allowed = allowed & (q < t)[None]
        return ~allowed[:, None]

    def forward(
        self, features: torch.Tensor, features_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """features [B, frames, mel] -> (tokens [B, T, out_dim], valid [B, T])"""
        x, valid = self.subsample_conv_projection(features, features_mask.bool())
        positions = self._rel_positions(x)
        masked = self._blocked_mask(valid)
        for layer in self.layers:
            x = layer(x, positions, masked)
        return self.output_proj(x), valid
