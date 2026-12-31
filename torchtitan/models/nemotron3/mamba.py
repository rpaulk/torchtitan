# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mamba-2 mixer of Nemotron 3 (HF ``NemotronHMamba2Mixer``, PyTorch path).

in_proj -> [gate z | x,B,C | dt]; depthwise causal conv1d + SiLU over x,B,C; dt = clamp(softplus(dt + dt_bias),
time_step_limit); A = -exp(A_log); chunked SSD scan with D skip in fp32; gated group RMSNorm (gate first, then a
norm per group of ``intermediate // n_groups`` channels); out_proj.

The mixer is a ``LinearAttention``, so it sits in ``layer.attention`` and the ``Decoder`` builds its metadata.
The token mixing is in ``InnerMamba2``, the place where fused kernels can be added later (none are here).

Packed documents: the conv window and the SSM state reset wherever ``positions`` restart at 0, with masks (no
host sync, no per-document loop), so a packed sequence gives the same output as each document run alone.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import torch_remat as remat
from torch import nn
from torch.distributed.tensor import distribute_tensor, DTensor
from torch.export import register_dataclass

from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import InnerAttention
from torchtitan.models.common.attention.linear_attention import LinearAttention
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import Conv1d
from torchtitan.models.common.ssd import ssd_scan

# Shape suffixes: T tokens, C conv channels, H mamba heads, P head_dim, G groups, N state size, W conv width.


# --------------------------------------------------------------------------------------------------------------
# Metadata
# --------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Mamba2Metadata:
    """Per-token document index (non-decreasing int32 ``[T]``); a document starts where positions are 0."""

    seq_idx: torch.Tensor

    def annotate_spmd_types(self) -> None:
        # Nothing to annotate: the mixer has no TP/CP sharding.
        pass


register_dataclass(Mamba2Metadata)


def seq_idx_from_positions(positions: torch.Tensor) -> torch.Tensor:
    positions = positions.reshape(-1)
    return torch.cumsum((positions == 0).to(torch.int32), dim=0).to(torch.int32)


# --------------------------------------------------------------------------------------------------------------
# PyTorch kernels
# --------------------------------------------------------------------------------------------------------------


def causal_conv1d_torch(
    x_TC: torch.Tensor,
    weight_CW: torch.Tensor,
    bias_C: torch.Tensor | None,
    seq_idx_T: torch.Tensor | None = None,
) -> torch.Tensor:
    """Depthwise causal conv + SiLU (HF ``causal_conv1d_fn`` with activation='silu').

    With ``seq_idx_T`` a tap that would read a token of an earlier document is dropped, i.e. the conv window
    restarts with zero history at each document start.
    """
    T, _ = x_TC.shape
    W = weight_CW.shape[-1]
    if seq_idx_T is None:
        out = F.conv1d(
            x_TC.transpose(0, 1).unsqueeze(0).to(weight_CW.dtype),
            weight_CW.unsqueeze(1),
            bias_C,
            padding=W - 1,
            groups=weight_CW.shape[0],
        )[0, :, :T].transpose(0, 1)
        return F.silu(out).to(x_TC.dtype)
    # Sum in fp32 and round once to the weight dtype, as F.conv1d does.
    x = x_TC.to(weight_CW.dtype).float()
    weight = weight_CW.float()
    out = torch.zeros_like(x) if bias_C is None else bias_C.float().expand_as(x)
    for k in range(min(W, T)):  # tap reading x[t - k] uses weight[:, W - 1 - k]
        shifted = x
        if k:
            same = torch.zeros(T, dtype=torch.bool, device=x.device)
            same[k:] = seq_idx_T[k:] == seq_idx_T[: T - k]
            shifted = F.pad(x[: T - k], (0, 0, k, 0)) * same[:, None]
        out = out + shifted * weight[:, W - 1 - k]
    return F.silu(out.to(weight_CW.dtype)).to(x_TC.dtype)


def mamba2_torch_kernel(
    xBC_TC: torch.Tensor,
    dt_TH: torch.Tensor,
    conv_weight_C1W: torch.Tensor,
    conv_bias_C: torch.Tensor | None,
    A_log_H: torch.Tensor,
    D_H: torch.Tensor,
    dt_bias_H: torch.Tensor,
    *,
    head_dim: int,
    n_groups: int,
    state_dim: int,
    chunk_size: int,
    time_step_limit: tuple[float, float],
    seq_idx_T: torch.Tensor | None,
) -> torch.Tensor:
    """conv1d+SiLU -> split x/B/C -> dt -> SSD scan. Returns ``[T, H, P]`` float32 (D skip included)."""
    T = xBC_TC.shape[0]
    H = dt_TH.shape[-1]
    xBC = causal_conv1d_torch(xBC_TC, conv_weight_C1W[:, 0], conv_bias_C, seq_idx_T)
    gn = n_groups * state_dim
    x, B, C = torch.split(xBC, [H * head_dim, gn, gn], dim=-1)
    # HF computes dt in the model dtype (bf16), not fp32.
    dt = F.softplus(dt_TH + dt_bias_H.to(dt_TH.dtype))
    dt = torch.clamp(dt, min=time_step_limit[0], max=time_step_limit[1])
    A = -torch.exp(A_log_H.float())
    if seq_idx_T is None:
        seq_idx_T = torch.zeros(T, dtype=torch.int32, device=x.device)
    return ssd_scan(
        x.reshape(T, H, head_dim),
        dt,
        A,
        B.reshape(T, n_groups, state_dim),
        C.reshape(T, n_groups, state_dim),
        D_H,
        seq_idx_T,
        chunk_size,
    )


# --------------------------------------------------------------------------------------------------------------
# Modules
# --------------------------------------------------------------------------------------------------------------


class InnerMamba2(InnerAttention):
    """Token mixing of a Mamba-2 layer: causal conv + SSD scan."""

    @dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        chunk_size: int

        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> Mamba2Metadata:
            del padding_mask, max_num_documents, max_context_length
            return Mamba2Metadata(seq_idx=seq_idx_from_positions(positions))

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.chunk_size = config.chunk_size

    def forward(
        self,
        xBC_TC: torch.Tensor,
        dt_TH: torch.Tensor,
        conv_weight_C1W: torch.Tensor,
        conv_bias_C: torch.Tensor | None,
        A_log_H: torch.Tensor,
        D_H: torch.Tensor,
        dt_bias_H: torch.Tensor,
        *,
        head_dim: int,
        n_groups: int,
        state_dim: int,
        time_step_limit: tuple[float, float],
        attention_metadata: Mamba2Metadata | None = None,
    ) -> torch.Tensor:
        return mamba2_torch_kernel(
            xBC_TC,
            dt_TH,
            conv_weight_C1W,
            conv_bias_C,
            A_log_H,
            D_H,
            dt_bias_H,
            head_dim=head_dim,
            n_groups=n_groups,
            state_dim=state_dim,
            chunk_size=self.chunk_size,
            time_step_limit=time_step_limit,
            seq_idx_T=None
            if attention_metadata is None
            else attention_metadata.seq_idx,
        )


class GatedGroupRMSNorm(Module):
    """HF NemotronHRMSNormGated: ``weight * rmsnorm_per_group(x * silu(gate))`` (gate BEFORE the norm).

    Upstream's GatedRMSNorm normalizes first and gates after, over the whole vector, so it does not fit.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        group_size: int
        eps: float = 1e-5

    def __init__(self, config: Config):
        super().__init__()
        assert config.dim % config.group_size == 0
        self.group_size = config.group_size
        self.eps = config.eps
        self.weight = nn.Parameter(torch.empty(config.dim))

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        h = x.float() * F.silu(gate.float())
        *prefix, n = h.shape
        h = h.view(*prefix, n // self.group_size, self.group_size)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.view(*prefix, n).to(input_dtype)


def _copy_full(param: torch.Tensor, full: torch.Tensor) -> None:
    """Copy a whole-parameter value into ``param``, which may be a shard (the values depend on the position)."""
    with torch.no_grad():
        if isinstance(param, DTensor):
            param.copy_(
                distribute_tensor(
                    full.to(param.device), param.device_mesh, param.placements
                )
            )
        else:
            param.copy_(full)


def a_log_init(param: torch.Tensor) -> None:
    """HF init: A = -(1..H), i.e. A_log = log(arange(1, H + 1))."""
    _copy_full(
        param, torch.log(torch.arange(1, param.shape[0] + 1, dtype=torch.float32))
    )


def make_dt_bias_init(
    time_step_min: float, time_step_max: float, time_step_floor: float
) -> Callable:
    """dt ~ logUniform(min, max) clamped at floor, stored as inverse softplus."""

    def init(param: torch.Tensor) -> None:
        log_min, log_max = math.log(time_step_min), math.log(time_step_max)
        dt = torch.exp(
            torch.rand(param.shape[0]) * (log_max - log_min) + log_min
        ).clamp(min=time_step_floor)
        _copy_full(param, dt + torch.log(-torch.expm1(-dt)))

    return init


class NemotronMamba2(LinearAttention):
    """Nemotron-H Mamba-2 mixer (HF NemotronHMamba2Mixer) as a torchtitan linear-attention layer."""

    @dataclass(kw_only=True, slots=True)
    class Config(LinearAttention.Config):
        # n_heads = mamba_num_heads
        head_dim: int
        n_groups: int
        state_dim: int
        time_step_limit: tuple[float, float] = (0.0, float("inf"))
        in_proj: Linear.Config
        conv1d: Conv1d.Config
        norm: GatedGroupRMSNorm.Config
        out_proj: Linear.Config

        @property
        def intermediate_size(self) -> int:
            return self.n_heads * self.head_dim

        @property
        def conv_dim(self) -> int:
            return self.intermediate_size + 2 * self.n_groups * self.state_dim

        def __post_init__(self):
            LinearAttention.Config.__post_init__(self)
            if self.n_heads % self.n_groups != 0:
                raise ValueError(
                    f"n_heads ({self.n_heads}) must be divisible by n_groups ({self.n_groups})"
                )
            want = self.intermediate_size + self.conv_dim + self.n_heads
            if self.in_proj.out_features != want:
                raise ValueError(
                    f"in_proj.out_features ({self.in_proj.out_features}) must be {want}"
                )
            if (
                self.conv1d.in_channels != self.conv_dim
                or self.conv1d.groups != self.conv_dim
            ):
                raise ValueError("conv1d must be depthwise over conv_dim channels")

        def flops(self, positions: torch.Tensor) -> int:
            # Chunked SSD per token and head: intra-chunk C.B and M.x (~chunk*(N+P)), state build and read
            # (~2*N*P), times 2 (mul+add) and 3 (fwd+bwd). Fixed per token, like other linear attention.
            assert isinstance(self.inner_attention, InnerMamba2.Config)
            chunk = self.inner_attention.chunk_size
            per_token = (
                2
                * self.n_heads
                * (
                    chunk * (self.state_dim + self.head_dim)
                    + 2 * self.state_dim * self.head_dim
                )
            )
            return 3 * per_token * positions.numel()

    def __init__(self, config: Config):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.n_groups = config.n_groups
        self.state_dim = config.state_dim
        self.intermediate_size = config.intermediate_size
        self.conv_dim = config.conv_dim
        self.time_step_limit = tuple(config.time_step_limit)
        self.in_proj = config.in_proj.build()
        self.conv1d = config.conv1d.build()
        self.A_log = nn.Parameter(torch.empty(config.n_heads))
        self.D = nn.Parameter(torch.empty(config.n_heads))
        self.dt_bias = nn.Parameter(torch.empty(config.n_heads))
        self.norm = config.norm.build()
        self.out_proj = config.out_proj.build()
        self.inner_attention = config.inner_attention.build()

    def forward(
        self, x_TD: torch.Tensor, attention_metadata: Mamba2Metadata | None = None
    ) -> torch.Tensor:
        dtype = x_TD.dtype
        projected = self.in_proj(x_TD)
        remat.recompute_needs_tensor(projected)
        gate, xBC, dt = torch.split(
            projected, [self.intermediate_size, self.conv_dim, self.n_heads], dim=-1
        )
        y_THP = self.inner_attention(
            xBC,
            dt,
            self.conv1d.weight,
            self.conv1d.bias,
            self.A_log,
            self.D,
            self.dt_bias,
            head_dim=self.head_dim,
            n_groups=self.n_groups,
            state_dim=self.state_dim,
            time_step_limit=self.time_step_limit,
            attention_metadata=attention_metadata,
        )
        y = self.norm(y_THP.reshape(x_TD.shape[0], -1), gate)
        return self.out_proj(y.to(dtype))


__all__ = [
    "GatedGroupRMSNorm",
    "InnerMamba2",
    "Mamba2Metadata",
    "NemotronMamba2",
    "a_log_init",
    "causal_conv1d_torch",
    "make_dt_bias_init",
    "seq_idx_from_positions",
]
