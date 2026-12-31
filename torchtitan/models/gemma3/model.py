# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma 3 text model (transformers ``Gemma3ForCausalLM``), built on the Gemma 4 modules.

Differences from Gemma 4: RMSNorm scales by ``1 + weight``; the softmax scale is
``query_pre_attn_scalar ** -0.5``; no V norm, layer scalar, KV sharing or PLE; the
global layers' RoPE uses linear frequency scaling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from torchtitan.models.common.decoder import TransformerBlock
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.gemma4.model import (
    Gemma4Attention,
    Gemma4Model,
    Gemma4RMSNorm,
    Gemma4RoPE,
)

from .state_dict_adapter import Gemma3StateDictAdapter


class Gemma3RMSNorm(Gemma4RMSNorm):
    """HF Gemma3RMSNorm: ``x / rms(x) * (1 + weight)`` in fp32, then cast back."""

    @dataclass(kw_only=True, slots=True)
    class Config(Gemma4RMSNorm.Config):
        pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = input.float()
        # pyrefly: ignore [unsupported-operation]
        out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + self.weight.float())).type_as(input)


class Gemma3RoPE(Gemma4RoPE):
    """Cos/sin RoPE in the activation dtype; ``factor`` divides the frequencies."""

    @dataclass(kw_only=True, slots=True)
    class Config(Gemma4RoPE.Config):
        factor: float = 1.0

    def _precompute_cache(self) -> torch.Tensor:
        cfg = self.config
        # On the CPU in fp32, as HF computes the frequencies when loading.
        exponents = torch.arange(0, cfg.dim, 2, dtype=torch.float32, device="cpu")
        # pyrefly: ignore [missing-attribute]
        inv_freq = 1.0 / (cfg.theta ** (exponents / cfg.dim)) / cfg.factor
        t = torch.arange(cfg.max_context_length, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq.to(t.device))
        angles = torch.cat([freqs, freqs], dim=-1)
        return torch.cat([angles.cos(), angles.sin()], dim=-1)


class Gemma3Attention(Gemma4Attention):
    """Gemma4Attention without V norm or sharing, with Gemma 3's query scale."""

    @dataclass(kw_only=True, slots=True)
    class Config(Gemma4Attention.Config):
        query_pre_attn_scalar: float

    def __init__(self, config: Config):
        super().__init__(config)
        self.scaling = config.query_pre_attn_scalar**-0.5


class Gemma3TransformerBlock(TransformerBlock):
    """HF Gemma3DecoderLayer: a norm before and after both sublayers."""

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        post_attention_norm: RMSNorm.Config
        post_ffn_norm: RMSNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.post_attention_norm = config.post_attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.post_ffn_norm = config.post_ffn_norm.build()

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata: Any,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
        per_layer_input: torch.Tensor | None = None,
        shared_kv_states: Any = None,
    ) -> torch.Tensor:
        # The last two are what Gemma4Model._decode passes; Gemma 3 has neither.
        del padding_mask, aux_loss_denominator, per_layer_input, shared_kv_states
        attn = self.attention(
            self.attention_norm(x), attention_metadata, positions, None
        )
        h = x + self.post_attention_norm(attn)
        return h + self.post_ffn_norm(self.feed_forward(self.ffn_norm(h)))


class Gemma3Model(Gemma4Model):
    """Gemma 3 text decoder: Gemma4Model's embedding scale and layer loop."""

    state_dict_adapter_cls = Gemma3StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Gemma4Model.Config):
        pass


__all__ = [
    "Gemma3Attention",
    "Gemma3Model",
    "Gemma3RMSNorm",
    "Gemma3RoPE",
    "Gemma3TransformerBlock",
]
