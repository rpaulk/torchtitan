# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma 4 MoE branch (26B-A4B), matching transformers Gemma4TextRouter + Gemma4TextExperts.

The router is Gemma-specific: it reads the pre-norm residual (experts read pre_ffn_norm_2(residual)) and
applies ``per_expert_scale`` after renormalising the top-k probabilities. Its scores and expert ids feed
``Gemma4RoutedExperts``: upstream ``RoutedExperts`` (token dispatcher + grouped matmul), except that the
experts compute in the activations' dtype as in HF, where upstream always casts to bfloat16.
HF's ``experts.gate_up_proj`` [E, 2F, D] is ``routed_experts.w13.weight`` [E, 2, F, D] here, and
``experts.down_proj`` [E, D, F] is ``routed_experts.w2.weight``.

Expert parallelism is not wired up: it also needs the tokens sharded across TP, as ``MoE`` does.
"""

from __future__ import annotations

from dataclasses import dataclass

import spmd_types as spmd

import torch
import torch.nn.functional as F
import torch_remat as remat
from torch import nn

from torchtitan.distributed.spmd_types import maybe_set_sparse_mesh

from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import GroupedLinear, Linear
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import EPDispatchMetadata


class Gemma4GroupedLinear(GroupedLinear):
    """``GroupedLinear`` computing in the input's dtype instead of bfloat16."""

    @dataclass(kw_only=True, slots=True)
    class Config(GroupedLinear.Config):
        pass

    def _grouped_mm(
        self,
        *,
        input_RI: torch.Tensor,
        weight_EOI: torch.Tensor,
        offsets_E: torch.Tensor,
    ) -> torch.Tensor:
        return torch._grouped_mm(
            input_RI,
            weight_EOI.to(input_RI.dtype).transpose(-2, -1),
            offs=offsets_E,
        )


class Gemma4RoutedExperts(RoutedExperts):
    """``RoutedExperts`` without the bfloat16 cast of the dispatched tokens.

    Parameters, dispatcher and EP score handling are upstream's. Output postprocessing is not supported.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(RoutedExperts.Config):
        pass

    def __init__(self, config: Config):
        if config.output_postprocess is not None:
            raise ValueError("Gemma4RoutedExperts does not support output_postprocess")
        super().__init__(config)

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        routing_map_TE: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        routed_input_RD, num_tokens_e, metadata = self.token_dispatcher.dispatch(
            x_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            routing_map_TE,
            padding_mask_T=padding_mask_T,
        )
        offsets_E = torch.cumsum(num_tokens_e, dim=0, dtype=torch.int32)
        with maybe_set_sparse_mesh():
            remat.recompute_needs_tensor(routed_input_RD)
            gate_up_R2F = self.w13(routed_input_RD, offsets_E)
            remat.recompute_needs_tensor(gate_up_R2F)
            hidden_RF = self.activation_fn(gate_up_R2F, offsets=offsets_E)
            routed_output_RD = self.w2(
                hidden_RF,
                offsets_E,
                scores_R=(
                    metadata.scores_R
                    if isinstance(metadata, EPDispatchMetadata)
                    else None
                ),
            )
        return self.token_dispatcher.combine(routed_output_RD, metadata, x_TD)


class Gemma4MoE(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        num_experts: int
        top_k: int
        eps: float = 1e-6
        gate: Linear.Config
        routed_experts: Gemma4RoutedExperts.Config

        def __post_init__(self) -> None:
            if self.routed_experts.w13.group_size != self.num_experts:
                raise ValueError("routed_experts must have num_experts experts")
            if self.routed_experts.token_dispatcher.top_k != self.top_k:
                raise ValueError("routed_experts must dispatch top_k routes per token")

    def __init__(self, config: Config):
        super().__init__()
        self.dim = config.dim
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.eps = config.eps
        self.gate = config.gate.build()
        self.scale = nn.Parameter(torch.ones(config.dim))
        self.per_expert_scale = nn.Parameter(torch.ones(config.num_experts))
        self.routed_experts = config.routed_experts.build()

    def reset_parameters(self) -> None:
        nn.init.ones_(self.scale)
        nn.init.ones_(self.per_expert_scale)

    def route(self, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = residual.float()
        x = x * torch.pow(x.pow(2).mean(-1, keepdim=True) + self.eps, -0.5)
        x = (x.type_as(residual) * self.scale) * (self.dim**-0.5)
        logits = self.gate(x)
        remat.recompute_needs_tensor(logits)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        weights, index = torch.topk(probs, k=self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights * self.per_expert_scale[index], index

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Expert input ``(T, D)``.
            residual: Router input ``(T, D)``.
        """
        scores_TK, expert_ids_TK = self.route(residual)
        routing_map_TE = torch.zeros(
            (x.shape[0], self.num_experts), dtype=torch.bool, device=x.device
        ).scatter_(-1, expert_ids_TK, True)
        # With TP but no sequence parallelism, every rank holds all tokens (Invariant).
        # The stock dispatcher mixes them with freshly built index tensors, which the
        # SPMD checker rejects, so skip the check and type the output like the input.
        with spmd.no_typecheck():
            out = self.routed_experts(x, scores_TK, expert_ids_TK, routing_map_TE)
        if spmd.is_type_checking():
            spmd.assert_type_like(out, x)
        return out
