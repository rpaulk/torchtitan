# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma 4 MoE branch (26B-A4B), matching transformers Gemma4TextRouter + Gemma4TextExperts.

Plain PyTorch (no expert parallelism yet): router reads the pre-norm residual, experts read
pre_ffn_norm_2(residual). Expert weights keep HF's layout: gate_up_proj [E, 2F, D], down_proj [E, D, F].
TODO (after parity): move experts onto upstream RoutedExperts for EP/grouped-mm.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import Linear


class Gemma4MoE(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        hidden_dim: int
        num_experts: int
        top_k: int
        eps: float = 1e-6
        gate: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.dim = config.dim
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.eps = config.eps
        self.gate = config.gate.build()
        self.scale = nn.Parameter(torch.ones(config.dim))
        self.per_expert_scale = nn.Parameter(torch.ones(config.num_experts))
        self.gate_up_proj = nn.Parameter(
            torch.empty(config.num_experts, 2 * config.hidden_dim, config.dim)
        )
        self.down_proj = nn.Parameter(
            torch.empty(config.num_experts, config.dim, config.hidden_dim)
        )

    def reset_parameters(self) -> None:
        nn.init.ones_(self.scale)
        nn.init.ones_(self.per_expert_scale)
        nn.init.trunc_normal_(self.gate_up_proj, std=0.02)
        nn.init.trunc_normal_(self.down_proj, std=0.02)

    def route(self, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = residual.float()
        x = x * torch.pow(x.pow(2).mean(-1, keepdim=True) + self.eps, -0.5)
        x = (x.type_as(residual) * self.scale) * (self.dim**-0.5)
        probs = F.softmax(self.gate(x), dim=-1, dtype=torch.float32)
        weights, index = torch.topk(probs, k=self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights * self.per_expert_scale[index], index

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        weights, index = self.route(residual)
        out = torch.zeros_like(x)
        for e in torch.unique(index).tolist():
            tok, slot = torch.where(index == e)
            gate, up = F.linear(x[tok], self.gate_up_proj[e]).chunk(2, dim=-1)
            y = F.linear(F.gelu(gate, approximate="tanh") * up, self.down_proj[e])
            out.index_add_(0, tok, (y * weights[tok, slot, None]).to(out.dtype))
        return out
