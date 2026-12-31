# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Apertus: pre-norm decoder with per-head QK norm and an xIELU feed-forward."""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
import torch_remat as remat
from torch import nn

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.attention import (
    FlexAttentionMetadata,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.norm import residual_sum_and_norm
from .state_dict_adapter import ApertusStateDictAdapter


class XIELUFeedForward(FeedForward):
    """down(xIELU(up(x))), matching transformers' Python xIELU."""

    @dataclass(kw_only=True, slots=True)
    class Config(FeedForward.Config):
        w1: Linear.Config  # up projection
        w2: Linear.Config  # down projection

    def __init__(self, config: Config):
        super().__init__()
        self.w1 = config.w1.build()
        self.w2 = config.w2.build()
        self.alpha_p = nn.Parameter(torch.empty(1))
        self.alpha_n = nn.Parameter(torch.empty(1))
        self.register_buffer("beta", torch.empty(()))
        self.register_buffer("eps", torch.empty(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.w1(x)
        remat.recompute_needs_tensor(h)
        alpha_p = F.softplus(self.alpha_p)
        # pyrefly: ignore [unsupported-operation]
        alpha_n = self.beta + F.softplus(self.alpha_n)
        h = torch.where(
            h > 0,
            alpha_p * h * h + self.beta * h,
            # pyrefly: ignore [no-matching-overload]
            (torch.expm1(torch.min(h, self.eps)) - h) * alpha_n + self.beta * h,
        )
        return self.w2(h)


class ApertusTransformerBlock(TransformerBlock):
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


class ApertusModel(Decoder):
    state_dict_adapter_cls = ApertusStateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        dim: int = 4096
        vocab_size: int = 131072
        # Apertus 1.5 keeps the decoder under ``model.language_model.`` next to
        # its image and audio tokenizers.
        multimodal_checkpoint: bool = False
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(
                regions=["loss", "rope", "residual_sum_and_norm"]
            )
        )

    def __init__(self, config: Config):
        super().__init__(config)

    def parallelize(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
        local_compile: LocalCompileConfig,
        activation_remat: ActivationRematConfig | None,
        dump_folder: str,
    ) -> "ApertusModel":
        if parallelism.tensor_parallel_degree > 1:
            raise ValueError("Apertus has no TP sharding for xIELU yet.")
        return super().parallelize(
            parallelism_context=parallelism_context,
            precision=precision,
            parallelism=parallelism,
            local_compile=local_compile,
            activation_remat=activation_remat,
            dump_folder=dump_folder,
        )
