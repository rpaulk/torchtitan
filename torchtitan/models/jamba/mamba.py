# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mamba-1 mixer and RMS norm of Jamba, following HF's PyTorch path."""

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.nn.functional as F
import torch_remat as remat
from torch import nn

from torchtitan.models.base.module import Module
from torchtitan.models.common import Conv1d, Linear, RMSNorm

__all__ = ["JambaRMSNorm", "JambaMamba", "selective_scan"]


class JambaRMSNorm(RMSNorm):
    """As HF: normalize in fp32, cast to the input dtype, then multiply the weight."""

    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = input.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(input.dtype)


def _scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``s[t] = a[t] * s[t-1] + b[t]`` along dim 0, by pairwise reduction
    (O(T) work, O(log T) vectorized steps)."""
    length = a.shape[0]
    if length == 1:
        return b.clone()
    pairs = length // 2
    a_left, a_right = a[0 : 2 * pairs : 2], a[1 : 2 * pairs : 2]
    odd = _scan(
        a_right * a_left, torch.addcmul(b[1 : 2 * pairs : 2], a_right, b[0 : 2 * pairs : 2])
    )
    out = torch.empty_like(b)
    out[0] = b[0]
    out[1::2] = odd
    rest = a[2::2]
    out[2::2] = torch.addcmul(b[2::2], rest, odd[: rest.shape[0]])
    return out


def _discretize(dt, A, B, x, document_start):
    """``a`` and ``b`` of ``s[t] = a[t] * s[t-1] + b[t]``, both ``(T, D, N)``.
    ``a[t] = 0`` restarts the state at a document start."""
    fp = torch.promote_types(dt.dtype, torch.float32)
    dt = dt.to(fp).unsqueeze(-1)
    a = torch.exp(A * dt).masked_fill_(document_start[:, None, None], 0.0)
    b = dt * B.to(fp).unsqueeze(1) * x.to(fp).unsqueeze(-1)
    return a, b


class _SelectiveScan(torch.autograd.Function):
    """``y[t, d] = C[t] . s[t, d]``. The ``(T, D, N)`` tensors are not saved for
    backward but recomputed there, so a layer keeps only ``(T, D)`` inputs."""

    @staticmethod
    def forward(ctx, dt, A, B, C, x, document_start):
        states = _scan(*_discretize(dt, A, B, x, document_start))
        ctx.save_for_backward(dt, A, B, C, x, document_start)
        # HF reads the fp32 states out in the input dtype.
        return torch.matmul(states.to(x.dtype), C.unsqueeze(-1)).squeeze(-1)

    @staticmethod
    def backward(ctx, grad_y):
        dt, A, B, C, x, document_start = ctx.saved_tensors
        a, b = _discretize(dt, A, B, x, document_start)
        states = _scan(a, b)
        del b
        grad_C = torch.matmul(grad_y.unsqueeze(1), states.to(x.dtype)).squeeze(1)

        # The adjoint is the same recurrence run from the end.
        grad_states = (grad_y.unsqueeze(-1) * C.unsqueeze(1)).to(states.dtype)
        next_a = torch.cat([a[1:], torch.zeros_like(a[:1])])
        grad_b = _scan(next_a.flip(0), grad_states.flip(0)).flip(0)
        del next_a, grad_states
        # d loss / d (A * dt), through a = exp(A * dt).
        grad_exp = torch.zeros_like(a)
        grad_exp[1:] = grad_b[1:] * states[:-1]
        grad_exp *= a
        del a, states

        dt_fp = dt.to(grad_b.dtype)
        grad_A = torch.einsum("tdn,td->dn", grad_exp, dt_fp)
        grad_dt = (grad_exp * A).sum(-1)
        del grad_exp
        # b = dt * B * x
        x_fp, B_fp = x.to(grad_b.dtype), B.to(grad_b.dtype)
        grad_bB = torch.einsum("tdn,tn->td", grad_b, B_fp)
        grad_dt += grad_bB * x_fp
        grad_x = grad_bB * dt_fp
        grad_B = torch.einsum("tdn,td->tn", grad_b, dt_fp * x_fp)
        return (
            grad_dt.to(dt.dtype),
            grad_A.to(A.dtype),
            grad_B.to(B.dtype),
            grad_C.to(C.dtype),
            grad_x.to(x.dtype),
            None,
        )


# Runs inside the mixer's local region, on local tensors.
spmd.register_local_autograd_function(_SelectiveScan)


def selective_scan(
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    x: torch.Tensor,
    document_start: torch.Tensor,
) -> torch.Tensor:
    """Mamba-1 scan of ``x`` ``(T, D)`` with step ``dt`` ``(T, D)``, decay ``A``
    ``(D, N)`` and ``B``, ``C`` ``(T, N)``. Discretization and states are fp32."""
    return _SelectiveScan.apply(dt, A, B, C, x, document_start)


class JambaMamba(Module):
    """Mamba-1 mixer over a packed ``(tokens, dim)`` sequence.

    The convolution and the state restart wherever ``positions == 0``. The scan
    runs in fp32; the readout ``C . state`` in the input dtype, as HF does.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        inner_dim: int
        state_size: int
        conv_kernel: int
        dt_rank: int
        in_proj: Linear.Config
        conv1d: Conv1d.Config
        x_proj: Linear.Config
        dt_proj: Linear.Config
        dt_norm: JambaRMSNorm.Config
        b_norm: JambaRMSNorm.Config
        c_norm: JambaRMSNorm.Config
        out_proj: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.inner_dim = config.inner_dim
        self.state_size = config.state_size
        self.conv_kernel = config.conv_kernel
        self.dt_rank = config.dt_rank
        self.in_proj = config.in_proj.build()
        self.conv1d = config.conv1d.build()
        self.x_proj = config.x_proj.build()
        self.dt_proj = config.dt_proj.build()
        self.dt_norm = config.dt_norm.build()
        self.b_norm = config.b_norm.build()
        self.c_norm = config.c_norm.build()
        self.out_proj = config.out_proj.build()
        self.A_log = nn.Parameter(torch.empty(config.inner_dim, config.state_size))
        self.D = nn.Parameter(torch.empty(config.inner_dim))

    def forward(self, x_TD: torch.Tensor, positions_T: torch.Tensor) -> torch.Tensor:
        length = x_TD.shape[0]
        proj = self.in_proj(x_TD)
        # Read by bare ops below, so a saved in_proj region must still recompute it.
        remat.recompute_needs_tensor(proj)
        h, gate = proj.chunk(2, dim=-1)

        # Leave conv_kernel - 1 zero slots before every document, so that the
        # depthwise conv never reads the previous one. The buffer is large
        # enough for any number of documents, keeping the shape static.
        document_start = positions_T == 0
        slot = torch.arange(length, device=x_TD.device) + (
            self.conv_kernel - 1
        ) * document_start.cumsum(0)
        padded = h.new_zeros(self.conv_kernel * length, self.inner_dim)
        padded = padded.index_copy(0, slot, h)
        conv = self.conv1d(padded.T.unsqueeze(0))[0, :, : padded.shape[0]].T
        h = F.silu(conv).index_select(0, slot).to(x_TD.dtype)

        x_out = self.x_proj(h)
        remat.recompute_needs_tensor(x_out)
        dt, b_in, c_in = x_out.split(
            [self.dt_rank, self.state_size, self.state_size], dim=-1
        )
        dt, b_in, c_in = self.dt_norm(dt), self.b_norm(b_in), self.c_norm(c_in)
        dt = F.linear(dt, self.dt_proj.weight)
        dt = F.softplus(dt + self.dt_proj.bias.to(dt.dtype))

        A = -torch.exp(self.A_log.float())
        y = selective_scan(dt, A, b_in, c_in.to(h.dtype), h, document_start)
        y = y + h * self.D.float()
        y = y * F.silu(gate)
        return self.out_proj(y.to(x_TD.dtype))
