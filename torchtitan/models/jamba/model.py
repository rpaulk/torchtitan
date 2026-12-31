# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Jamba: attention blocks interleaved among Mamba-1 blocks, each with a SwiGLU FFN.

With ``num_experts > 1`` (Jamba2 Mini), every other layer's FFN is an ``MoE``. As the
released config.json asks, there is no router auxiliary loss.
"""

from dataclasses import dataclass, field

import torch
import torch_remat as remat

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import Attention, AttentionMetadataMap
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.norm import InputDtypeRMSNorm

from .mamba import JambaMamba
from .state_dict_adapter import JambaStateDictAdapter

__all__ = ["JambaModel", "JambaAttentionBlock", "JambaMambaBlock"]


class JambaAttentionBlock(TransformerBlock):
    """Pre-norm GQA (no positional encoding) and SwiGLU."""

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        # pyrefly: ignore [bad-override]
        attention_norm: InputDtypeRMSNorm.Config
        # pyrefly: ignore [bad-override]
        ffn_norm: InputDtypeRMSNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()

    def forward(self, x, attention_metadata, positions):
        attn_out = self.attention(self.attention_norm(x), attention_metadata, positions)
        remat.recompute_needs_tensor(attn_out)
        h = x + attn_out
        ffn_out = self.feed_forward(self.ffn_norm(h))
        remat.recompute_needs_tensor(ffn_out)
        return h + ffn_out


class JambaMambaBlock(Module):
    """Pre-norm Mamba-1 mixer and SwiGLU."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        mamba: JambaMamba.Config
        feed_forward: Module.Config
        mamba_norm: InputDtypeRMSNorm.Config
        ffn_norm: InputDtypeRMSNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        self.mamba = config.mamba.build()
        self.feed_forward = config.feed_forward.build()
        self.mamba_norm = config.mamba_norm.build()
        self.ffn_norm = config.ffn_norm.build()

    def forward(self, x, positions):
        mamba_out = self.mamba(self.mamba_norm(x), positions)
        remat.recompute_needs_tensor(mamba_out)
        h = x + mamba_out
        ffn_out = self.feed_forward(self.ffn_norm(h))
        remat.recompute_needs_tensor(ffn_out)
        return h + ffn_out


class JambaModel(Decoder):
    state_dict_adapter_cls = JambaStateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(regions=["loss"])
        )

        @property
        def first_full_attention(self) -> Attention.Config | None:
            # Mamba blocks have no attention.
            return next(
                (
                    layer.attention
                    for layer in self.layers
                    if isinstance(layer, JambaAttentionBlock.Config)
                ),
                None,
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
    ) -> "JambaModel":
        if parallelism.tensor_parallel_degree > 1:
            raise NotImplementedError("Jamba has no TP sharding for the Mamba mixer.")
        if parallelism.expert_parallel_degree > 1:
            raise NotImplementedError("Jamba has no expert parallelism.")
        if parallelism.context_parallel_degree > 1:
            raise NotImplementedError("Jamba's Mamba scan has no context parallelism.")
        return super().parallelize(
            parallelism_context=parallelism_context,
            precision=precision,
            parallelism=parallelism,
            local_compile=local_compile,
            activation_remat=activation_remat,
            dump_folder=dump_folder,
        )

    def forward_embeddings(
        self,
        h: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ):
        del padding_mask, aux_loss_denominators
        if positions is None:
            positions = torch.arange(h.shape[0], device=h.device)
        for layer in self.layers.values():
            if isinstance(layer, JambaMambaBlock):
                # pyrefly: ignore [not-callable]
                h = layer(h, positions)
            else:
                metadata = (
                    None
                    if attention_metadata is None
                    else attention_metadata.get(type(layer.attention.inner_attention))
                )
                h = layer(h, metadata, positions)
        h = self._pre_lm_head_norm_and_gather(h)
        if self._skip_lm_head:
            return h
        return self.lm_head(h) if self.lm_head is not None else h
