# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Falcon-H1's Mamba-2 mixer, following HF's PyTorch path (``FalconH1Mixer``)."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
import torch_remat as remat
from torch import nn

from torchtitan.models.base.module import Module
from torchtitan.models.common import Conv1d, Linear, RMSNorm

__all__ = ["FalconH1GatedRMSNorm", "FalconH1Mamba", "ssd_scan"]


class FalconH1GatedRMSNorm(RMSNorm):
    """RMS norm over ``n_groups`` groups, with a SiLU gate before or after it."""

    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        n_groups: int = 1
        norm_before_gate: bool = True

    def __init__(self, config: Config):
        super().__init__(config)
        self.n_groups = config.n_groups
        self.norm_before_gate = config.norm_before_gate

    def forward(self, input: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x = input.float()
        if not self.norm_before_gate:
            x = x * F.silu(gate.float())
        x = x.view(x.shape[0], self.n_groups, -1)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        x = (self.weight.view(self.n_groups, -1) * x).view(input.shape)
        if self.norm_before_gate:
            x = x * F.silu(gate.float())
        return x.to(input.dtype)


def _segsum(x: torch.Tensor) -> torch.Tensor:
    """``out[..., i, j] = x[j+1] + ... + x[i]`` for ``j <= i``, else -inf."""
    t = x.shape[-1]
    ones = torch.ones(t, t, dtype=torch.bool, device=x.device)
    x = x.unsqueeze(-1).expand(*x.shape, t).masked_fill(~ones.tril(-1), 0.0)
    return torch.cumsum(x, -2).masked_fill(~ones.tril(), -torch.inf)


def ssd_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    doc: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """HF's chunked state-space-duality scan over one packed sequence, in fp32.

    ``x`` is ``[T, H, P]``, ``dt`` ``[T, H]``, ``a`` and ``d`` ``[H]``, ``b`` and ``c``
    ``[T, G, N]``, ``doc`` ``[T]`` non-negative document ids. No state crosses from
    one document to another. Returns ``[T, H, P]``.
    """
    length, heads, p = x.shape
    x, dt, b, c = x.float(), dt.float(), b.float(), c.float()
    pad = (chunk_size - length % chunk_size) % chunk_size
    n = (length + pad) // chunk_size

    def chunks(t: torch.Tensor) -> torch.Tensor:
        t = F.pad(t, (0, 0) * (t.ndim - 1) + (0, pad))
        return t.reshape(n, chunk_size, *t.shape[1:])

    b = chunks(b.repeat_interleave(heads // b.shape[1], 1))
    c = chunks(c.repeat_interleave(heads // c.shape[1], 1))
    residual = d.view(1, heads, 1) * x
    a_cl = chunks(dt * a).permute(0, 2, 1)  # [chunk, head, position]
    x = chunks(x * dt.unsqueeze(-1))
    doc = F.pad(doc, (0, pad), value=-1).reshape(n, chunk_size)
    end_doc = doc[:, -1]
    # Document of the state entering chunk i; -2 is the empty initial state.
    state_doc = F.pad(end_doc, (1, 0), value=-2)
    a_cum = torch.cumsum(a_cl, -1)

    # Within a chunk: position s feeds position l of the same document.
    same = doc.unsqueeze(2) == doc.unsqueeze(1)
    decay = torch.exp(_segsum(a_cl)) * same.unsqueeze(1)
    g = torch.einsum("clhn,cshn->clsh", c, b)
    y_diag = torch.einsum("clsh,cshp->clhp", g * decay.permute(0, 2, 3, 1), x)

    # State each chunk leaves for its last document.
    to_end = torch.exp(a_cum[..., -1:] - a_cum) * (doc == end_doc[:, None])[:, None]
    local = torch.einsum("clhn,clhp->chpn", b * to_end.permute(0, 2, 1)[..., None], x)

    # Across chunks, only between states of the same document.
    local = torch.cat([torch.zeros_like(local[:1]), local])
    chunk_decay = torch.exp(_segsum(F.pad(a_cum[..., -1].T, (1, 0))))  # [H, i, z]
    chunk_decay = chunk_decay * (state_doc[:, None] == state_doc[None, :])
    states = torch.einsum("hiz,zhpn->ihpn", chunk_decay, local)[:-1]
    carries = doc == state_doc[:-1, None]
    y_off = torch.einsum("clhn,chpn->clhp", c, states)
    y_off = y_off * (torch.exp(a_cum) * carries[:, None]).permute(0, 2, 1)[..., None]

    return (y_diag + y_off).reshape(n * chunk_size, heads, p)[:length] + residual


class FalconH1Mamba(Module):
    """Mamba-2 mixer over a packed ``(tokens, dim)`` sequence.

    The convolution and the state restart wherever ``positions == 0``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        inner_dim: int
        num_heads: int
        head_dim: int
        state_size: int
        n_groups: int
        conv_kernel: int
        chunk_size: int
        in_multiplier: float
        section_multipliers: tuple[float, ...]
        time_step_limit: tuple[float, float]
        in_proj: Linear.Config
        conv1d: Conv1d.Config
        norm: FalconH1GatedRMSNorm.Config | None
        out_proj: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.inner_dim = config.inner_dim
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.state_size = config.state_size
        self.n_groups = config.n_groups
        self.conv_kernel = config.conv_kernel
        self.chunk_size = config.chunk_size
        self.in_multiplier = config.in_multiplier
        self.section_multipliers = config.section_multipliers
        self.time_step_limit = config.time_step_limit
        self.in_proj = config.in_proj.build()
        self.conv1d = config.conv1d.build()
        self.norm = None if config.norm is None else config.norm.build()
        self.out_proj = config.out_proj.build()
        self.dt_bias = nn.Parameter(torch.empty(config.num_heads))
        self.A_log = nn.Parameter(torch.empty(config.num_heads))
        self.D = nn.Parameter(torch.empty(config.num_heads))

    def forward(self, x_TD: torch.Tensor, positions_T: torch.Tensor) -> torch.Tensor:
        length = x_TD.shape[0]
        ssm = self.n_groups * self.state_size
        conv_dim = self.inner_dim + 2 * ssm
        proj = self.in_proj(x_TD * self.in_multiplier)
        # Read by bare ops below, so a saved in_proj region must still recompute it.
        remat.recompute_needs_tensor(proj)
        # HF's MuP vector, built in the projection's dtype so it rounds alike.
        sizes = (self.inner_dim, self.inner_dim, ssm, ssm, self.num_heads)
        proj = proj * torch.cat(
            [
                proj.new_full((size,), m)
                for size, m in zip(sizes, self.section_multipliers, strict=True)
            ]
        )
        gate, h, dt = proj.split([self.inner_dim, conv_dim, self.num_heads], -1)

        # Leave conv_kernel - 1 zero slots before every document, so that the
        # depthwise conv never reads the previous one. The buffer fits any
        # number of documents, keeping the shape static.
        document_start = positions_T == 0
        doc = document_start.cumsum(0)
        slot = torch.arange(length, device=x_TD.device) + (self.conv_kernel - 1) * doc
        padded = h.new_zeros(self.conv_kernel * length, conv_dim)
        padded = padded.index_copy(0, slot, h)
        conv = self.conv1d(padded.T.unsqueeze(0).to(self.conv1d.weight.dtype))
        conv = conv[0, :, : padded.shape[0]].T
        h = F.silu(conv).index_select(0, slot).to(x_TD.dtype)

        x, b_in, c_in = h.split([self.inner_dim, ssm, ssm], -1)
        dt = F.softplus(dt + self.dt_bias.to(dt.dtype)).clamp(*self.time_step_limit)
        y = ssd_scan(
            x.reshape(length, self.num_heads, self.head_dim),
            dt,
            -torch.exp(self.A_log.float()),
            b_in.reshape(length, self.n_groups, self.state_size),
            c_in.reshape(length, self.n_groups, self.state_size),
            self.D,
            doc,
            self.chunk_size,
        ).reshape(length, self.inner_dim)
        y = y * F.silu(gate) if self.norm is None else self.norm(y, gate)
        return self.out_proj(y.to(x_TD.dtype))
