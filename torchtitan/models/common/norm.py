# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared normalization modules."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.distributed.local_compile import local_compile
from torchtitan.models.base.module import Module
from torchtitan.models.common.activation import UnaryActivationFn
from torchtitan.models.common.nn_modules import RMSNorm

# T = tokens, D = model dimension.


class GatedRMSNorm(Module):
    """Apply RMSNorm followed by a unary gate activation."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        eps: float
        activation_fn: UnaryActivationFn.Config

    def __init__(self, config: Config):
        super().__init__()
        self.eps = config.eps
        self.activation_fn = config.activation_fn.build()
        self.weight = nn.Parameter(torch.empty(config.dim))

    @local_compile("gated_rmsnorm", is_batch_invariant=False, is_bitwise=False)
    def forward(
        self,
        input: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        input_dtype = input.dtype
        normalized = F.rms_norm(
            input.float(),
            (input.shape[-1],),
            self.weight.float(),
            self.eps,
        )
        return (normalized * self.activation_fn(gate.float())).to(input_dtype)


class InputDtypeRMSNorm(RMSNorm):
    """Normalize in fp32, round to the input dtype, then multiply by the weight.

    ``nn.RMSNorm`` multiplies by the weight before rounding, which differs in bf16.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        # False leaves the product in the dtype that input and weight promote to.
        cast_output: bool = True

    def __init__(self, config: Config):
        super().__init__(config)
        self.cast_output = config.cast_output

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = input.float()
        # pyrefly: ignore [unsupported-operation]
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        out = self.weight * x.to(input.dtype)
        return out.to(input.dtype) if self.cast_output else out


class SiLUGatedGroupRMSNorm(RMSNorm):
    """RMS norm over ``num_groups`` equal channel groups with a SiLU gate, in fp32.

    Mamba-2's output norm (Falcon-H1, Nemotron 3). ``norm_before_gate`` gates the
    normalized and scaled value; otherwise the gate is applied to the input.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        num_groups: int
        norm_before_gate: bool

    def __init__(self, config: Config):
        super().__init__(config)
        self.num_groups = config.num_groups
        self.norm_before_gate = config.norm_before_gate

    # pyrefly: ignore [bad-override]
    def forward(self, input: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x = input.float()
        if not self.norm_before_gate:
            x = x * F.silu(gate.float())
        x = x.view(x.shape[0], self.num_groups, -1)
        # pyrefly: ignore [unsupported-operation]
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        x = (self.weight.view(self.num_groups, -1) * x).view(input.shape)
        if self.norm_before_gate:
            x = x * F.silu(gate.float())
        return x.to(input.dtype)


@local_compile("residual_sum_and_norm", is_batch_invariant=False, is_bitwise=False)
def residual_sum_and_norm(
    residual_TD: torch.Tensor,
    delta_TD: torch.Tensor,
    norm: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the residual sum and its module-normalized value.

    Example:
        x, ffn_input = residual_sum_and_norm(x, attn_out, self.ffn_norm)
    """
    h_TD = residual_TD + delta_TD
    return h_TD, norm(h_TD)


__all__ = [
    "GatedRMSNorm",
    "InputDtypeRMSNorm",
    "SiLUGatedGroupRMSNorm",
    "residual_sum_and_norm",
]
