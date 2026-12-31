# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Granite (dense): the Llama 3 decoder with four extra scalars.

As in transformers' ``GraniteForCausalLM``:

* ``attention_multiplier`` is the softmax scale (it replaces 1/sqrt(head_dim));
* ``embedding_multiplier`` scales the token embeddings;
* ``residual_multiplier`` scales both residual branches of every block;
* ``logits_scaling`` divides the logits.
"""

from dataclasses import dataclass

import torch
import torch_remat as remat

from torchtitan.models.common.attention import (
    FlexAttentionMetadata,
    GQAttention,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.embedding import VocabParallelEmbedding
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.norm import residual_sum_and_norm
from torchtitan.models.llama3.model import Llama3Model, Llama3TransformerBlock



class GraniteAttention(GQAttention):
    @dataclass(kw_only=True, slots=True)
    class Config(GQAttention.Config):
        attention_multiplier: float

    def __init__(self, config: Config):
        super().__init__(config)
        self.scaling = config.attention_multiplier


class GraniteEmbedding(VocabParallelEmbedding):
    @dataclass(kw_only=True, slots=True)
    class Config(VocabParallelEmbedding.Config):
        multiplier: float = 1.0

    def __init__(self, config: Config):
        super().__init__(config)
        self.multiplier = config.multiplier

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return super().forward(input) * self.multiplier


class GraniteLMHead(Linear):
    """``lm_head`` whose output is divided by ``logits_scaling``.

    Scaling here, not in the model's forward, also covers callers that apply
    ``lm_head`` themselves (chunked loss).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        logits_scaling: float = 1.0

    def __init__(self, config: Config):
        super().__init__(config)
        self.logits_scaling = config.logits_scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x) / self.logits_scaling


class GraniteTransformerBlock(Llama3TransformerBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(Llama3TransformerBlock.Config):
        residual_multiplier: float = 1.0

    def __init__(self, config: Config):
        super().__init__(config)
        self.residual_multiplier = config.residual_multiplier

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
        attn_out = attn_out * self.residual_multiplier
        h, ffn_input = residual_sum_and_norm(x, attn_out, self.ffn_norm)
        ffn_out = self.feed_forward(ffn_input)
        remat.recompute_needs_tensor(ffn_out)
        return h + ffn_out * self.residual_multiplier


class GraniteModel(Llama3Model):
    # HF names its weights and lays out Q/K exactly as HF Llama does, so the
    # inherited Llama3StateDictAdapter applies.

    @dataclass(kw_only=True, slots=True)
    class Config(Llama3Model.Config):
        dim: int = 2560
        vocab_size: int = 100352
