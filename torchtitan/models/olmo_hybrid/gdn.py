# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""OLMo Hybrid's Gated DeltaNet on the shared ``GDN`` module.

Differences from the shared inner GDN: beta is ``beta_scale * sigmoid(b)``, and the
head widths (96 for Q/K, 192 for V) are not ones the fused kernel takes.

Attention Gym's GDN kernels do not run on ROCm, and do not run on CPU. There the
convolution is ``F.conv1d`` and the recurrence is ``chunked_delta_rule``, HF's
fp32 chunked algorithm with a state reset between packed documents.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from torchtitan.models.common.attention.gdn import InnerGDN
from torchtitan.models.common.attention.linear_attention import chunk_kernel_options
from torchtitan.models.common.attn_gym import (
    chunk_gdn,
    ContextParallelRouting,
    l2norm,
)

__all__ = ["chunked_delta_rule", "OlmoHybridInnerGDN"]

_FUSED_HEAD_DIMS = (64, 128)
_CHUNK = 64


def _use_fused(x: torch.Tensor) -> bool:
    """Whether Attention Gym's kernels can run on ``x``."""
    return (
        x.is_cuda
        and torch.version.hip is None
        and x.dtype in (torch.float16, torch.bfloat16)
    )


def _document_ids(tokens: int, cu_seqlens: torch.Tensor | None, device) -> torch.Tensor:
    """The document of each packed token; trailing padding gets its own id."""
    if cu_seqlens is None:
        return torch.zeros(tokens, dtype=torch.long, device=device)
    return torch.bucketize(
        torch.arange(tokens, device=device, dtype=cu_seqlens.dtype),
        cu_seqlens,
        right=True,
    )


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def chunked_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    documents: torch.Tensor,
) -> torch.Tensor:
    """The gated delta rule over one packed sequence.

    ``q`` and ``k`` are ``[T, HK, K]`` (``q`` already scaled), ``v`` is ``[T, H, V]``
    with ``H`` a multiple of ``HK``, ``g`` (log decay) and ``beta`` are ``[T, H]``
    and ``documents`` is ``[T]``, non-decreasing and non-negative. The state is
    zero at the start of every document. Returns ``[T, H, V]``.
    """
    tokens, heads = v.shape[:2]
    if q.shape[1] != heads:
        q, k = (t.repeat_interleave(heads // t.shape[1], 1) for t in (q, k))
    pad = (_CHUNK - tokens % _CHUNK) % _CHUNK
    chunks = (tokens + pad) // _CHUNK

    def split(t: torch.Tensor) -> torch.Tensor:
        """``[T, H, D]`` to ``[H, chunks, chunk, D]``."""
        t = F.pad(t, (0, 0, 0, 0, 0, pad))
        return t.reshape(chunks, _CHUNK, heads, -1).permute(2, 0, 1, 3)

    q, k, v, g, beta = map(split, (q, k, v, g.unsqueeze(-1), beta.unsqueeze(-1)))
    documents = F.pad(documents, (0, pad), value=-2).reshape(chunks, _CHUNK)
    # The document of the state entering each chunk; -1 for the empty first one.
    entering = F.pad(documents[:-1, -1], (1, 0), value=-1)
    cum = g.squeeze(-1).cumsum(-1)  # [H, chunks, chunk]

    same = documents.unsqueeze(2) == documents.unsqueeze(1)
    upper = torch.ones(_CHUNK, _CHUNK, dtype=torch.bool, device=q.device).triu(1)
    decay = cum.unsqueeze(-1) - cum.unsqueeze(-2)
    decay = decay.masked_fill(upper | ~same, -torch.inf).exp()

    # What each position reads of the entering state, and leaves in the next one.
    read = (cum.exp() * (documents == entering[:, None])).unsqueeze(-1)
    to_end = (cum[..., -1:] - cum).exp() * (documents == documents[:, -1:])
    carry = cum[..., -1].exp() * (documents[:, -1] == entering)  # [H, chunks]

    k_beta = k * beta
    system = (k_beta @ k.transpose(-1, -2)) * decay
    within = (q @ k.transpose(-1, -2)) * decay
    values = torch.linalg.solve_triangular(
        system, v * beta, upper=False, unitriangular=True
    )
    keys = torch.linalg.solve_triangular(
        system, k_beta * read, upper=False, unitriangular=True
    )
    q = q * read
    k = k * to_end.unsqueeze(-1)

    state = v.new_zeros(heads, k.shape[-1], v.shape[-1])
    outputs = []
    for i in range(chunks):
        update = values[:, i] - keys[:, i] @ state
        outputs.append(q[:, i] @ state + within[:, i] @ update)
        state = state * carry[:, i, None, None] + k[:, i].transpose(-1, -2) @ update
    out = torch.stack(outputs, dim=1).flatten(1, 2)
    return out[:, :tokens].transpose(0, 1)


class OlmoHybridInnerGDN(InnerGDN):
    """Gated DeltaNet with a scaled beta and arbitrary head widths.

    The fused chunk kernel needs equal Q/K and V head widths of 64 or 128. The
    recurrence is linear in the value columns, so Q/K are zero-padded to that
    width (a zero column changes neither the norm nor any dot product) and each
    value head is zero-padded and split into several value heads that share its
    query, key, decay and beta.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(InnerGDN.Config):
        beta_scale: float = 1.0
        """2.0 allows negative eigenvalues (``linear_allow_neg_eigval``)."""

    def __init__(self, config: Config):
        super().__init__(config)
        self.beta_scale = config.beta_scale

    def _compute_gdn_gates(
        self,
        a_TH: torch.Tensor,
        b_TH: torch.Tensor,
        A_log_H: torch.Tensor,
        dt_bias_H: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g_TH, beta_TH = InnerGDN._compute_gdn_gates(a_TH, b_TH, A_log_H, dt_bias_H)
        return g_TH, beta_TH * self.beta_scale

    def short_convolution(
        self,
        x_TC: torch.Tensor,
        weight_C1W: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        *,
        cu_seqlens: torch.Tensor | None,
        routing: ContextParallelRouting | None,
    ) -> torch.Tensor:
        if initial_state is not None or cu_seqlens is None or _use_fused(x_TC):
            return super().short_convolution(
                x_TC,
                weight_C1W,
                initial_state,
                cu_seqlens=cu_seqlens,
                routing=routing,
            )
        # Leave kernel - 1 zero slots before every document, so that the depthwise
        # conv never reads the previous one. The size fits every document.
        tokens, channels = x_TC.shape
        history = weight_C1W.shape[-1] - 1
        documents = _document_ids(tokens, cu_seqlens, x_TC.device)
        slots = torch.arange(tokens, device=x_TC.device) + history * (documents + 1)
        padded = x_TC.new_zeros(tokens + history * (cu_seqlens.numel() + 1), channels)
        padded = padded.index_copy(0, slots, x_TC)
        out = F.conv1d(padded.T.unsqueeze(0), weight_C1W, groups=channels)
        # Output i of the unpadded conv ends at slot i + history.
        return F.silu(out[0].T.index_select(0, slots - history))

    def gdn_core(
        self,
        xq_THK: torch.Tensor,
        xk_THK: torch.Tensor,
        xv_THV: torch.Tensor,
        g_TH: torch.Tensor,
        beta_TH: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None,
        routing: ContextParallelRouting | None,
    ) -> torch.Tensor:
        del routing
        key_dim = xq_THK.shape[-1]
        if _use_fused(xq_THK) and key_dim <= _FUSED_HEAD_DIMS[-1]:
            return self._fused_core(
                xq_THK, xk_THK, xv_THV, g_TH, beta_TH, cu_seqlens=cu_seqlens
            )
        # HF normalizes and runs the recurrence in fp32.
        with torch.autocast(device_type=xq_THK.device.type, enabled=False):
            out_THV = chunked_delta_rule(
                _l2norm(xq_THK.float()) * key_dim**-0.5,
                _l2norm(xk_THK.float()),
                xv_THV.float(),
                g_TH.float(),
                beta_TH.float(),
                _document_ids(xq_THK.shape[0], cu_seqlens, xq_THK.device),
            )
        return out_THV.to(xv_THV.dtype)

    def _fused_core(
        self,
        xq_THK: torch.Tensor,
        xk_THK: torch.Tensor,
        xv_THV: torch.Tensor,
        g_TH: torch.Tensor,
        beta_TH: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None,
    ) -> torch.Tensor:
        key_dim, value_dim = xq_THK.shape[-1], xv_THV.shape[-1]
        width = next(w for w in _FUSED_HEAD_DIMS if key_dim <= w)
        splits = -(-value_dim // width)
        query, key = (
            l2norm(F.pad(t, (0, width - key_dim)).unsqueeze(0), cu_seqlens=cu_seqlens)
            for t in (xq_THK, xk_THK)
        )
        value = (
            F.pad(xv_THV, (0, splits * width - value_dim))
            .unflatten(-1, (splits, width))
            .flatten(1, 2)
            .unsqueeze(0)
        )
        out_BTHV, _ = chunk_gdn(
            query,
            key,
            value,
            g_TH.repeat_interleave(splits, dim=-1).unsqueeze(0),
            beta_TH.repeat_interleave(splits, dim=-1).unsqueeze(0),
            cu_seqlens=cu_seqlens,
            scale=key_dim**-0.5,
            impl="fused",
            kernel_options=chunk_kernel_options(query),
        )
        out_THV = out_BTHV.squeeze(0).unflatten(1, (-1, splits)).flatten(-2)
        return out_THV[..., :value_dim].contiguous()
