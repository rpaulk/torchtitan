# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Depthwise causal convolutions over packed documents.

No output reads a token of an earlier document. The two functions accumulate
differently, so they round differently: each model keeps its HF reference's.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F

__all__ = ["masked_document_conv_sum", "padded_document_conv"]

# T = packed tokens, C = channels, W = kernel width.


def padded_document_conv(
    x_TC: torch.Tensor,
    doc_T: torch.Tensor,
    kernel_size: int,
    num_documents: int,
    conv: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``conv`` with ``kernel_size - 1`` zero slots before every document.

    ``doc_T`` is non-decreasing in ``[0, num_documents]``; the bound keeps the
    padded shape static. ``conv`` is a causal depthwise conv from ``[1, C, S]``
    to at least ``S`` outputs, output ``i`` ending at input ``i``.

    Returns the padded output ``[S, C]`` and each token's slot ``[T]`` in it. The
    caller selects the slots, so that it applies its activation before or after,
    as its reference does (the two round differently on CPU in backward).
    """
    tokens, channels = x_TC.shape
    history = kernel_size - 1
    slot_T = torch.arange(tokens, device=x_TC.device) + history * doc_T
    padded = x_TC.new_zeros(tokens + history * num_documents, channels)
    padded = padded.index_copy(0, slot_T, x_TC)
    out = conv(padded.T.unsqueeze(0))
    return out[0, :, : padded.shape[0]].T, slot_T


def masked_document_conv_sum(
    x_TC: torch.Tensor,
    weight_CW: torch.Tensor,
    bias_C: torch.Tensor | None,
    doc_T: torch.Tensor,
) -> torch.Tensor:
    """``bias + sum_k x[t - k] * weight[:, W - 1 - k]`` over the taps inside the
    document of ``t``, returned unrounded in fp32.

    ``doc_T`` holds non-negative, non-decreasing document ids.
    """
    tokens = x_TC.shape[0]
    x, weight = x_TC.float(), weight_CW.float()
    out = torch.zeros_like(x) if bias_C is None else bias_C.float().expand_as(x)
    for k in range(min(weight.shape[-1], tokens)):
        shifted = x
        if k:
            same_T = F.pad(doc_T, (k, -k), value=-1) == doc_T
            shifted = F.pad(x, (0, 0, k, -k)) * same_T[:, None]
        out = out + shifted * weight[:, -1 - k]
    return out
