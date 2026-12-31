# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Cohere2 (Command R7B) text decoder, as transformers' ``Cohere2ForCausalLM``.

- One LayerNorm (no bias, fp32) per block feeds attention and FFN in parallel.
- Sliding-window layers use interleaved RoPE; full-attention layers use none.
- Logits are multiplied by ``logit_scale``.

Command R7B's weights are released under CC-BY-NC 4.0 (non-commercial use only,
plus Cohere Labs' acceptable use policy).
"""

from dataclasses import dataclass, field

import torch
import torch_remat as remat

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common import ComplexRoPE, Linear, RMSNorm
from torchtitan.models.common.decoder import Decoder, TransformerBlock

from .state_dict_adapter import Cohere2StateDictAdapter


class Cohere2LayerNorm(RMSNorm):
    """HF Cohere2LayerNorm: a LayerNorm without bias, computed in fp32.

    Subclasses RMSNorm for its weight-only parameter and Config type; the
    forward also subtracts the mean.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = input.float()
        mean = x.mean(-1, keepdim=True)
        variance = (x - mean).pow(2).mean(-1, keepdim=True)
        # pyrefly: ignore [unsupported-operation]
        x = (x - mean) * torch.rsqrt(variance + self.eps)
        return (self.weight.float() * x).to(input.dtype)


class Cohere2RoPE(ComplexRoPE):
    """ComplexRoPE with HF's precision.

    HF computes ``inv_freq`` on the CPU when loading, and rounds cos/sin to the
    hidden dtype before rotating in fp32.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(ComplexRoPE.Config):
        pass

    def _precompute_cache(self) -> torch.Tensor:
        cfg = self.config
        with torch.device("cpu"):
            inv_freq_F = cfg.inv_freq()
        positions_P = torch.arange(cfg.max_context_length)
        angles_PF = torch.outer(positions_P.float(), inv_freq_F.to(positions_P.device))
        return torch.polar(torch.ones_like(angles_PF), angles_PF)

    def _reshape_cache(
        self,
        query: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cache = super()._reshape_cache(query, positions)
        if query.dtype == torch.float32:
            return cache
        # Complex in eager mode, the real (cos, sin) view under compile.
        if cache.is_complex():
            return torch.view_as_complex(
                torch.view_as_real(cache).to(query.dtype).float()
            )
        return cache.to(query.dtype).float()


class Cohere2LMHead(Linear):
    """lm_head with HF's ``logit_scale``.

    The scale lives here, not in the model forward, because the chunked loss
    skips the model head and calls ``lm_head`` directly.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        logit_scale: float = 1.0

    def __init__(self, config: Config):
        super().__init__(config)
        self.logit_scale = config.logit_scale

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return super().forward(input) * self.logit_scale


class Cohere2TransformerBlock(TransformerBlock):
    """``x + attention(norm(x)) + feed_forward(norm(x))``."""

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        pass

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        # ``ffn_norm`` is not built: both branches share ``attention_norm``.

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ):
        del aux_loss_denominator, padding_mask
        normed = self.attention_norm(x)
        remat.recompute_needs_tensor(normed)
        attn_out = self.attention(normed, attention_metadata, positions)
        remat.recompute_needs_tensor(attn_out)
        ffn_out = self.feed_forward(normed)
        return x + attn_out + ffn_out


class Cohere2Model(Decoder):
    state_dict_adapter_cls = Cohere2StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        dim: int = 4096
        vocab_size: int = 256000
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(regions=["loss", "rope"])
        )

    def __init__(self, config: Config):
        super().__init__(config)
