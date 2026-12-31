# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Falcon-H1: each layer runs attention and a Mamba-2 mixer in parallel, then an MLP."""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common import Linear, VocabParallelEmbedding
from torchtitan.models.common.attention import (
    FlexAttentionMetadata,
    GQAttention,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.feed_forward import DenseFeedForward

from .mamba import FalconH1Mamba
from .state_dict_adapter import FalconH1StateDictAdapter

__all__ = [
    "FalconH1Attention",
    "FalconH1Embedding",
    "FalconH1FeedForward",
    "FalconH1LMHead",
    "FalconH1Model",
    "FalconH1TransformerBlock",
]


class FalconH1Embedding(VocabParallelEmbedding):
    @dataclass(kw_only=True, slots=True)
    class Config(VocabParallelEmbedding.Config):
        multiplier: float

    def __init__(self, config: Config):
        super().__init__(config)
        self.multiplier = config.multiplier

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return super().forward(input) * self.multiplier


class FalconH1LMHead(Linear):
    """The multiplier lives here because the chunked loss calls ``lm_head`` directly."""

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        multiplier: float

    def __init__(self, config: Config):
        super().__init__(config)
        self.multiplier = config.multiplier

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return super().forward(input) * self.multiplier


class FalconH1Attention(GQAttention):
    """GQA with the keys scaled by ``key_multiplier``."""

    @dataclass(kw_only=True, slots=True)
    class Config(GQAttention.Config):
        key_multiplier: float

    def __init__(self, config: Config):
        super().__init__(config)
        self.key_multiplier = config.key_multiplier

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xq_THK, xk_THK, xv_THV = self.qkv_linear(x_TD)
        remat.recompute_needs_tensor(xq_THK, xk_THK)
        xk_THK = xk_THK * self.key_multiplier
        # pyrefly: ignore [not-callable]
        xq_THK, xk_THK = self.rope(xq_THK, xk_THK, positions)

        out_THV = remat.region(
            self.inner_attention,
            self.remat_region_name("inner_attention"),
            recompute=self.remat_should_recompute("inner_attention"),
        )(
            xq_THK,
            xk_THK,
            xv_THV,
            attention_metadata=attention_metadata,
            scale=self.scaling,
            enable_gqa=self.enable_gqa,
        )
        remat.recompute_needs_tensor(out_THV)
        out_THV = out_THV.contiguous()
        return self.wo(out_THV.view(out_THV.shape[0], -1))


class FalconH1FeedForward(DenseFeedForward):
    """``down(up(x) * silu(gate(x) * g)) * d``."""

    @dataclass(kw_only=True, slots=True)
    class Config(DenseFeedForward.Config):
        gate_multiplier: float
        down_multiplier: float

    def __init__(self, config: Config):
        super().__init__(config)
        self.gate_multiplier = config.gate_multiplier
        self.down_multiplier = config.down_multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up_T2F = self.w13(x)
        remat.recompute_needs_tensor(gate_up_T2F)
        gate, up = gate_up_T2F.unbind(-2)
        hidden = up * F.silu(gate * self.gate_multiplier)
        remat.recompute_needs_tensor(hidden)
        out = self.w2(hidden)
        remat.recompute_needs_tensor(out)
        return out * self.down_multiplier


class FalconH1TransformerBlock(TransformerBlock):
    """``h = x + mamba(n) + attention(n)`` with ``n = norm(x)``, then a pre-norm MLP."""

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        mamba: FalconH1Mamba.Config
        attention_in_multiplier: float
        attention_out_multiplier: float
        ssm_out_multiplier: float

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.mamba = config.mamba.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.attention_in_multiplier = config.attention_in_multiplier
        self.attention_out_multiplier = config.attention_out_multiplier
        self.ssm_out_multiplier = config.ssm_out_multiplier

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ):
        del padding_mask, aux_loss_denominator
        if positions is None:
            positions = torch.arange(x.shape[0], device=x.device)
        n = self.attention_norm(x)
        remat.recompute_needs_tensor(n)
        mamba_out = self.mamba(n, positions)
        attn_out = self.attention(
            n * self.attention_in_multiplier, attention_metadata, positions
        )
        remat.recompute_needs_tensor(mamba_out, attn_out)
        h = x + (
            mamba_out * self.ssm_out_multiplier
            + attn_out * self.attention_out_multiplier
        )
        remat.recompute_needs_tensor(h)
        ffn_out = self.feed_forward(self.ffn_norm(h))
        remat.recompute_needs_tensor(ffn_out)
        return h + ffn_out


class FalconH1Model(Decoder):
    state_dict_adapter_cls = FalconH1StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(
                regions=["loss", "fused_binary_activation", "rope"]
            )
        )

    def parallelize(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
        local_compile: LocalCompileConfig,
        activation_remat: ActivationRematConfig | None,
        dump_folder: str,
    ) -> "FalconH1Model":
        if parallelism.tensor_parallel_degree > 1:
            raise NotImplementedError("Falcon-H1 has no TP sharding for the mixer.")
        if parallelism.context_parallel_degree > 1:
            raise NotImplementedError("Falcon-H1's Mamba scan cannot be split by CP.")
        return super().parallelize(
            parallelism_context=parallelism_context,
            precision=precision,
            parallelism=parallelism,
            local_compile=local_compile,
            activation_remat=activation_remat,
            dump_folder=dump_folder,
        )
