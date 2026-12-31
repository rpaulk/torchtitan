# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Feed-forward layers of Nemotron 3: ungated relu^2 MLP and MoE (HF ``NemotronHMLP`` / ``NemotronHMoE``).

The common ``MoE`` / ``RoutedExperts`` are not used: they need gated experts and cast to bf16. Experts here run in
the dtype of their weights, and the router computes in fp32.

Router (HF ``NemotronHTopkRouter``): sigmoid scores; experts are chosen on ``scores + e_score_correction_bias``,
optionally limited to groups (each group scored by its top-2 sum); their weights are the unbiased scores,
renormalized and scaled by ``routed_scaling_factor``. The correction bias is a frozen buffer: there is no
load-balancing update.

With latent projections (3 Super and Ultra), the routed experts sit between ``fc1_latent_proj`` and ``fc2_latent_proj``; the
router and the shared expert read the full hidden state.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
import torch_remat as remat
from torch import nn

from torchtitan.models.base.module import Module
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.linear import Linear


def relu2(x: torch.Tensor) -> torch.Tensor:
    return torch.square(F.relu(x))


class NemotronMLP(FeedForward):
    """Ungated MLP: ``down_proj(relu(up_proj(x))**2)``."""

    @dataclass(kw_only=True, slots=True)
    class Config(FeedForward.Config):
        up_proj: Linear.Config
        down_proj: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.up_proj = config.up_proj.build()
        self.down_proj = config.down_proj.build()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up = self.up_proj(x)
        remat.recompute_needs_tensor(up)
        return self.down_proj(relu2(up))


class NemotronTopkRouter(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        num_experts: int
        top_k: int
        n_group: int = 1
        topk_group: int = 1
        norm_topk_prob: bool = True
        routed_scaling_factor: float = 1.0
        init_std: float = 0.02
        # fp32 master weights stay fp32 under mixed precision, as in HF. The parameter itself takes the model's
        # dtype: FSDP needs one dtype, so a hard-coded fp32 would break full-bf16 training.
        preserve_dtype_params: tuple[str, ...] = ("weight",)

    def __init__(self, config: Config):
        super().__init__()
        if config.num_experts % config.n_group:
            raise ValueError("num_experts must be divisible by n_group")
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.init_std = config.init_std
        self.weight = nn.Parameter(torch.empty(config.num_experts, config.dim))
        self.register_buffer(
            "e_score_correction_bias",
            torch.zeros(config.num_experts, dtype=torch.float32),
            persistent=True,
        )

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, std=self.init_std)

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        device = buffer_device or self.e_score_correction_bias.device
        self.e_score_correction_bias = torch.zeros(
            self.num_experts, dtype=torch.float32, device=device
        )

    def forward(self, x_TD: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = F.linear(x_TD.float(), self.weight.float())
        scores = logits.sigmoid()
        choice = scores + self.e_score_correction_bias.float()
        if self.n_group > 1:
            per_group = self.num_experts // self.n_group
            group_scores = (
                choice.view(-1, self.n_group, per_group).topk(2, dim=-1)[0].sum(-1)
            )
            group_idx = torch.topk(
                group_scores, k=self.topk_group, dim=-1, sorted=False
            )[1]
            group_mask = torch.zeros_like(group_scores).scatter_(1, group_idx, 1)
            score_mask = (
                group_mask.unsqueeze(-1)
                .expand(-1, self.n_group, per_group)
                .reshape(-1, self.num_experts)
            )
            choice = choice.masked_fill(~score_mask.bool(), float("-inf"))
        index = torch.topk(choice, k=self.top_k, dim=-1, sorted=False)[1]
        weights = scores.gather(1, index)
        if self.norm_topk_prob:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return weights * self.routed_scaling_factor, index


class NemotronExperts(Module):
    """Routed experts in HF layout: up_proj [E, F, D], down_proj [E, D, F]."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        hidden_dim: int
        num_experts: int
        init_std: float = 0.02

    def __init__(self, config: Config):
        super().__init__()
        self.num_experts = config.num_experts
        self.init_std = config.init_std
        self.up_proj = nn.Parameter(
            torch.empty(config.num_experts, config.hidden_dim, config.dim)
        )
        self.down_proj = nn.Parameter(
            torch.empty(config.num_experts, config.dim, config.hidden_dim)
        )

    def reset_parameters(self) -> None:
        nn.init.normal_(self.up_proj, std=self.init_std)
        nn.init.normal_(self.down_proj, std=self.init_std)

    def forward(
        self, x_TD: torch.Tensor, weights_TK: torch.Tensor, index_TK: torch.Tensor
    ) -> torch.Tensor:
        out = torch.zeros_like(x_TD)
        # unbind once: indexing per expert would allocate a full [E, ...] gradient for every expert.
        up, down = self.up_proj.unbind(0), self.down_proj.unbind(0)
        for e in torch.unique(index_TK).tolist():
            tok, slot = torch.where(index_TK == e)
            h = relu2(F.linear(x_TD[tok], up[e]))
            y = F.linear(h, down[e]) * weights_TK[tok, slot, None]
            out.index_add_(0, tok, y.to(out.dtype))
        return out


class NemotronMoE(FeedForward):
    @dataclass(kw_only=True, slots=True)
    class Config(FeedForward.Config):
        gate: NemotronTopkRouter.Config
        experts: NemotronExperts.Config
        shared_experts: NemotronMLP.Config | None = None
        # Set together: the routed experts then see dim = latent size.
        fc1_latent_proj: Linear.Config | None = None
        fc2_latent_proj: Linear.Config | None = None

    def __init__(self, config: Config):
        super().__init__()
        self.gate = config.gate.build()
        self.experts = config.experts.build()
        self.shared_experts = (
            config.shared_experts.build() if config.shared_experts is not None else None
        )
        self.fc1_latent_proj = (
            config.fc1_latent_proj.build()
            if config.fc1_latent_proj is not None
            else None
        )
        self.fc2_latent_proj = (
            config.fc2_latent_proj.build()
            if config.fc2_latent_proj is not None
            else None
        )
        self.top_k = config.gate.top_k
        self.num_experts = config.gate.num_experts

    def forward(self, x_TD: torch.Tensor) -> torch.Tensor:
        weights, index = self.gate(x_TD)
        # The router and the shared expert read the full hidden state.
        h = x_TD
        if self.fc1_latent_proj is not None:
            h = self.fc1_latent_proj(h)
            remat.recompute_needs_tensor(h)
        out = self.experts(h, weights, index)
        if self.fc2_latent_proj is not None:
            out = self.fc2_latent_proj(out)
        if self.shared_experts is not None:
            shared = self.shared_experts(x_TD)
            remat.recompute_needs_tensor(shared)
            out = out + shared
        return out


__all__ = [
    "NemotronExperts",
    "NemotronMLP",
    "NemotronMoE",
    "NemotronTopkRouter",
    "relu2",
]
