# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mixture-of-experts block for Nemotron 3 (non-gated experts, sigmoid group-limited router)."""

import torch
import torch.nn.functional as F
from torch import nn

from torchtitan.models.nemotron3.layers import NemotronMLP


class NemotronMoE(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        moe_intermediate_size: int,
        shared_intermediate_size: int,
        n_experts: int,
        top_k: int,
        n_group: int,
        topk_group: int,
        routed_scaling_factor: float,
        norm_topk_prob: bool,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_experts = n_experts
        self.top_k = top_k
        self.n_group = n_group
        self.topk_group = topk_group
        self.routed_scaling_factor = routed_scaling_factor
        self.norm_topk_prob = norm_topk_prob

        self.experts = nn.Module()
        self.experts.up_proj = nn.Parameter(torch.empty(n_experts, moe_intermediate_size, hidden_size))
        self.experts.down_proj = nn.Parameter(torch.empty(n_experts, hidden_size, moe_intermediate_size))
        self.gate = nn.Module()
        self.gate.weight = nn.Parameter(torch.zeros(n_experts, hidden_size, dtype=torch.float32))
        self.gate.register_buffer("e_score_correction_bias", torch.zeros(n_experts, dtype=torch.float32))
        self.shared_experts = NemotronMLP(hidden_size, shared_intermediate_size)

    def _route(self, x: torch.Tensor):
        logits = F.linear(x.float(), self.gate.weight.float())
        scores = logits.sigmoid()
        choice = scores + self.gate.e_score_correction_bias
        group_scores = choice.view(-1, self.n_group, self.n_experts // self.n_group).topk(2, dim=-1)[0].sum(-1)
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores).scatter_(1, group_idx, 1)
        score_mask = group_mask.unsqueeze(-1).expand(-1, self.n_group, self.n_experts // self.n_group)
        score_mask = score_mask.reshape(-1, self.n_experts)
        choice = choice.masked_fill(~score_mask.bool(), float("-inf"))
        idx = torch.topk(choice, k=self.top_k, dim=-1, sorted=False)[1]
        weights = scores.gather(1, idx)
        if self.norm_topk_prob:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return weights * self.routed_scaling_factor, idx

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        flat = hidden_states.reshape(-1, self.hidden_size)
        weights, idx = self._route(flat)
        out = torch.zeros_like(flat)
        for e in range(self.n_experts):
            token_idx, pos = torch.where(idx == e)
            if token_idx.numel() == 0:
                continue
            h = F.linear(flat[token_idx], self.experts.up_proj[e])
            h = F.relu(h).square()
            h = F.linear(h, self.experts.down_proj[e])
            h = h * weights[token_idx, pos, None]
            out.index_add_(0, token_idx, h.to(out.dtype))
        return out.view(orig_shape) + self.shared_experts(hidden_states)
