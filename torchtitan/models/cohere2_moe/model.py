# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Cohere2 MoE (Command A+) text decoder, as transformers' ``Cohere2MoeForCausalLM``.

- One LayerNorm (no bias, fp32) per block feeds attention and the MoE in parallel.
- Sliding-window layers use interleaved RoPE; full-attention MoE layers use none.
- The router scores the top-k experts with a sigmoid of their logits, renormalized
  to sum to one (``expert_selection_fn="sigmoid"``, ``norm_topk_prob``).
- The routed output and the shared experts' output are averaged.
- Experts compute in the activations' dtype, as in HF.

The released checkpoint is a ``cohere2_vision`` wrapper. Only its text model is
ported: **vision is not done**. Logits are multiplied by ``logit_scale`` as
``Cohere2MoeForCausalLM`` does; the vision wrapper does not, and the released
value is 1.0.

Command A+'s weights are released under Apache 2.0.
"""

from dataclasses import dataclass

import torch

from torchtitan.models.cohere2.model import Cohere2Model
from torchtitan.models.common.moe import MoE
from torchtitan.models.gemma4.moe import Gemma4RoutedExperts

from .state_dict_adapter import Cohere2MoEStateDictAdapter


class Cohere2MoERoutedExperts(Gemma4RoutedExperts):
    """Routed experts computing in the input's dtype, pluggable into ``MoE``.

    Gemma 4's class keeps HF's precision (no bfloat16 cast); ``MoE`` also passes
    ``padding_mask_T``, which the stock dispatch does not use either.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Gemma4RoutedExperts.Config):
        pass

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        routing_map_TE: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del padding_mask_T
        return super().forward(
            x_TD, topk_scores_TK, topk_expert_ids_TK, routing_map_TE
        )


class Cohere2MoEFeedForward(MoE):
    """``MoE`` with HF's ``shared_expert_combination_strategy``.

    ``output_scale=0.5`` turns ``MoE``'s routed + shared sum into their average.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(MoE.Config):
        output_scale: float = 1.0

    def __init__(self, config: Config):
        super().__init__(config)
        self.output_scale = config.output_scale

    def forward(self, x_TD: torch.Tensor, **kwargs) -> torch.Tensor:
        return super().forward(x_TD, **kwargs) * self.output_scale


class Cohere2MoEModel(Cohere2Model):
    """``Cohere2Model`` (same block: ``x + attention(norm(x)) + ff(norm(x))``) with MoE."""

    state_dict_adapter_cls = Cohere2MoEStateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Cohere2Model.Config):
        pass
