# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mamba-2 mixer for Nemotron-H hybrid layers.

Follows the HF ``NemotronHMamba2Mixer`` torch path: in_proj, causal depthwise
conv + SiLU, chunked state-space scan, gated RMS norm, out_proj.
"""

import torch
import torch.nn.functional as F
from torch import nn


def _segsum(x: torch.Tensor) -> torch.Tensor:
    t = x.size(-1)
    x = x.unsqueeze(-1).expand(*x.shape, t)
    lower = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device), -1)
    x = x.masked_fill(~lower, 0.0)
    x = torch.cumsum(x, -2)
    keep = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device))
    return x.masked_fill(~keep, -torch.inf)


class NemotronRMSNormGated(nn.Module):
    """Gated RMS norm over groups of ``group_size`` channels (gate applied first)."""

    def __init__(self, intermediate_size: int, group_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(intermediate_size))
        self.group_size = group_size
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        x = hidden_states.float() * F.silu(gate.float())
        g = x.view(*x.shape[:-1], -1, self.group_size)
        g = g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + self.eps)
        return (g.view(x.shape) * self.weight.float()).to(dtype)


class NemotronMamba2Mixer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        state_size: int,
        n_groups: int,
        conv_kernel: int,
        chunk_size: int = 128,
        eps: float = 1e-5,
        use_bias: bool = False,
        use_conv_bias: bool = True,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.state_size = state_size
        self.n_groups = n_groups
        self.conv_kernel = conv_kernel
        self.chunk_size = chunk_size
        self.intermediate_size = num_heads * head_dim
        self.conv_dim = self.intermediate_size + 2 * n_groups * state_size

        self.in_proj = nn.Linear(
            hidden_size,
            self.intermediate_size + self.conv_dim + num_heads,
            bias=use_bias,
        )
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=conv_kernel,
            groups=self.conv_dim,
            padding=conv_kernel - 1,
            bias=use_conv_bias,
        )
        self.dt_bias = nn.Parameter(torch.ones(num_heads))
        self.A_log = nn.Parameter(torch.zeros(num_heads))
        self.D = nn.Parameter(torch.ones(num_heads))
        self.norm = NemotronRMSNormGated(
            self.intermediate_size, self.intermediate_size // n_groups, eps
        )
        self.out_proj = nn.Linear(self.intermediate_size, hidden_size, bias=use_bias)

    def _ssd(self, x, dt, a, b_in, c_in):
        """Chunked state-space duality scan. x [B,L,H,P], dt [B,L,H], a [H],
        b_in/c_in [B,L,G,N]. Returns [B,L,H,P]."""
        # HF mamba2_chunk_scan runs the whole scan in fp32, whatever the input dtype.
        x, dt, b_in, c_in = x.float(), dt.float(), b_in.float(), c_in.float()
        bsz, length, heads, p = x.shape
        n_state, cs = self.state_size, self.chunk_size
        pad = (cs - length % cs) % cs
        b_in = b_in.repeat_interleave(heads // self.n_groups, 2)
        c_in = c_in.repeat_interleave(heads // self.n_groups, 2)
        if pad:
            x = F.pad(x, (0, 0, 0, 0, 0, pad))
            dt = F.pad(dt, (0, 0, 0, pad))
            b_in = F.pad(b_in, (0, 0, 0, 0, 0, pad))
            c_in = F.pad(c_in, (0, 0, 0, 0, 0, pad))
        n = (length + pad) // cs
        x_c = (x * dt.unsqueeze(-1)).view(bsz, n, cs, heads, p)
        a_c = (dt * a).view(bsz, n, cs, heads).permute(0, 3, 1, 2)
        b_c = b_in.view(bsz, n, cs, heads, n_state)
        c_c = c_in.view(bsz, n, cs, heads, n_state)
        a_cum = torch.cumsum(a_c, -1)

        l_mat = torch.exp(_segsum(a_c))
        y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", c_c, b_c, l_mat, x_c)

        states = torch.einsum(
            "bclhn,bhcl,bclhp->bchpn", b_c, torch.exp(a_cum[..., -1:] - a_cum), x_c
        )
        states = torch.cat([torch.zeros_like(states[:, :1]), states], 1)
        decay = torch.exp(_segsum(F.pad(a_cum[..., -1], (1, 0))))
        states = torch.einsum("bhzc,bchpn->bzhpn", decay, states)[:, :-1]
        y_off = torch.einsum(
            "bclhn,bchpn,bhcl->bclhp", c_c, states, torch.exp(a_cum)
        )
        return (y_diag + y_off).reshape(bsz, length + pad, heads, p)[:, :length]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, length, _ = hidden_states.shape
        z, xbc, dt = torch.split(
            self.in_proj(hidden_states),
            [self.intermediate_size, self.conv_dim, self.num_heads],
            -1,
        )
        conv = self.conv1d(xbc.transpose(1, 2))[..., :length]
        x, b_in, c_in = torch.split(
            F.silu(conv.transpose(1, 2)),
            [self.intermediate_size, self.n_groups * self.state_size, self.n_groups * self.state_size],
            -1,
        )
        dt = F.softplus(dt + self.dt_bias).clamp(0.0, float("inf"))
        a = -torch.exp(self.A_log.float())
        x = x.reshape(bsz, length, self.num_heads, self.head_dim)
        y = self._ssd(
            x,
            dt,
            a,
            b_in.reshape(bsz, length, self.n_groups, self.state_size),
            c_in.reshape(bsz, length, self.n_groups, self.state_size),
        )
        # D residual uses the undiscretised fp32 x, as HF does; the scan output stays fp32.
        y = y + x.float() * self.D.float().view(1, 1, self.num_heads, 1)
        y = self.norm(y.reshape(bsz, length, self.intermediate_size), z)
        return self.out_proj(y.to(hidden_states.dtype))
