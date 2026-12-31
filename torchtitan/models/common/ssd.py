# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Chunked Mamba-2 SSD (state space duality) scan."""

import torch
import torch.nn.functional as F

__all__ = ["ssd_scan"]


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

    The math of HF's Mamba-2 ``mamba2_chunk_scan``, with the state reset between
    documents.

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
