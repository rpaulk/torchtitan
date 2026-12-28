# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Arcee AFM: a pre-norm GQA decoder with YaRN RoPE and a ReLU^2 feed-forward.

The norm and the rotation are computed in the dtypes HF ``modeling_arcee`` uses.
"""

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.attention import (
    FlexAttentionMetadata,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.norm import residual_sum_and_norm
from torchtitan.models.common.rope import CosSinRoPE

from .state_dict_adapter import AFMStateDictAdapter


class AFMRMSNorm(RMSNorm):
    """HF ArceeRMSNorm: normalize in fp32, round to the input dtype, then scale.

    ``nn.RMSNorm`` multiplies by the weight before rounding, which differs in bf16.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = input.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * x.to(input.dtype)).to(input.dtype)


class AFMRoPE(CosSinRoPE):
    """HF ArceeRotaryEmbedding: default or YaRN frequencies.

    As HF, YaRN's attention factor multiplies cos and sin (not the softmax
    scale), and the rotation runs in the query's dtype (the shared CosSinRoPE
    rotates in fp32).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(CosSinRoPE.Config):
        # YaRN extension factor; None selects the unscaled frequencies.
        yarn_factor: float | None = None
        original_max_position_embeddings: int = 4096
        beta_fast: float = 32.0
        beta_slow: float = 1.0
        truncate: bool = True
        yarn_attention_factor: float = 1.0

        def inv_freq(self) -> torch.Tensor:
            """FP32 inverse frequencies, in HF ``_compute_yarn_parameters`` order."""
            # On the CPU, as HF computes them when loading.
            exponents = torch.arange(0, self.dim, 2, dtype=torch.float32, device="cpu")
            pos_freqs = self.theta ** (exponents / self.dim)
            if self.yarn_factor is None:
                return 1.0 / pos_freqs

            def correction_dim(num_rotations: float) -> float:
                return (
                    self.dim
                    * math.log(
                        self.original_max_position_embeddings
                        / (num_rotations * 2 * math.pi)
                    )
                ) / (2 * math.log(self.theta))

            low = correction_dim(self.beta_fast)
            high = correction_dim(self.beta_slow)
            if self.truncate:
                low, high = math.floor(low), math.ceil(high)
            low, high = max(low, 0), min(high, self.dim - 1)
            if low == high:
                high += 0.001
            ramp = torch.clamp(
                (torch.arange(self.dim // 2, dtype=torch.float32, device="cpu") - low)
                / (high - low),
                0,
                1,
            )
            extrapolation = 1.0 / pos_freqs
            interpolation = 1.0 / (self.yarn_factor * pos_freqs)
            weight = 1 - ramp
            return interpolation * (1 - weight) + extrapolation * weight

    def _precompute_cache(self) -> torch.Tensor:
        cfg = self.config
        assert isinstance(cfg, AFMRoPE.Config)
        positions = torch.arange(cfg.max_context_length, dtype=torch.float32)
        angles = torch.outer(positions, cfg.inv_freq().to(positions.device))
        angles = torch.cat([angles, angles], dim=-1)
        scale = cfg.yarn_attention_factor
        return torch.cat([angles.cos() * scale, angles.sin() * scale], dim=-1)

    @staticmethod
    def apply_rotary_emb(
        query: torch.Tensor,
        key: torch.Tensor | None,
        rope_cache: torch.Tensor,
        *,
        inverse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inverse:
            raise NotImplementedError("AFMRoPE does not support inverse rotation.")
        head_dim = query.shape[-1]
        cos = rope_cache[..., :head_dim].to(query.dtype)
        sin = rope_cache[..., head_dim:].to(query.dtype)

        def rotate(x: torch.Tensor) -> torch.Tensor:
            return x * cos + CosSinRoPE._rotate_half(x) * sin

        if key is None:
            return rotate(query)
        return rotate(query), rotate(key)


class ReLU2FeedForward(FeedForward):
    """w2(relu(w1(x))^2)."""

    @dataclass(kw_only=True, slots=True)
    class Config(FeedForward.Config):
        w1: Linear.Config  # up projection
        w2: Linear.Config  # down projection

    def __init__(self, config: Config):
        super().__init__()
        self.w1 = config.w1.build()
        self.w2 = config.w2.build()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.w1(x)
        remat.recompute_needs_tensor(h)
        return self.w2(torch.square(F.relu(h)))


class AFMTransformerBlock(TransformerBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        pass

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ):
        del aux_loss_denominator, padding_mask
        attn_out = self.attention(self.attention_norm(x), attention_metadata, positions)
        remat.recompute_needs_tensor(attn_out)
        h, ffn_input = residual_sum_and_norm(x, attn_out, self.ffn_norm)
        ffn_out = self.feed_forward(ffn_input)
        return h + ffn_out


class AFMModel(Decoder):
    state_dict_adapter_cls = AFMStateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        dim: int = 2560
        vocab_size: int = 128004
        # "rope" is left out: compiled bf16 math can round differently from HF's.
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(regions=["loss"])
        )

    def __init__(self, config: Config):
        super().__init__(config)
