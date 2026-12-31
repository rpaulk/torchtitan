# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""OLMo Hybrid: Gated DeltaNet layers, with a NoPE attention layer every few layers.

The attention layers are OLMo 3's post-norm blocks; the Gated DeltaNet layers are
pre-norm.
"""

from dataclasses import dataclass

import torch
import torch_remat as remat

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.attention import AttentionMetadata
from torchtitan.models.common.decoder import TransformerBlock
from torchtitan.models.olmo3.model import Olmo3Model

from .state_dict_adapter import OlmoHybridStateDictAdapter

__all__ = ["OlmoHybridLinearBlock", "OlmoHybridModel"]


class OlmoHybridLinearBlock(TransformerBlock):
    """``h = x + gdn(norm(x))`` then ``h + mlp(norm(h))``.

    The Gated DeltaNet module is ``attention``, as the decoder expects.
    """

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
        attention_metadata: AttentionMetadata | None,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ):
        del positions, padding_mask, aux_loss_denominator
        attn_out = self.attention(self.attention_norm(x), attention_metadata)
        remat.recompute_needs_tensor(attn_out)
        h = x + attn_out
        remat.recompute_needs_tensor(h)
        ffn_out = self.feed_forward(self.ffn_norm(h))
        remat.recompute_needs_tensor(ffn_out)
        return h + ffn_out


class OlmoHybridModel(Olmo3Model):
    state_dict_adapter_cls = OlmoHybridStateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Olmo3Model.Config):
        pass

    def parallelize(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
        local_compile: LocalCompileConfig,
        activation_remat: ActivationRematConfig | None,
        dump_folder: str,
    ) -> "OlmoHybridModel":
        if parallelism.context_parallel_degree > 1:
            # The shared context-parallel GDN does not scale beta.
            raise NotImplementedError("OLMo Hybrid has no context parallelism.")
        # Olmo3Model rejects TP.
        # pyrefly: ignore [bad-return]
        return super().parallelize(
            parallelism_context=parallelism_context,
            precision=precision,
            parallelism=parallelism,
            local_compile=local_compile,
            activation_remat=activation_remat,
            dump_folder=dump_folder,
        )
