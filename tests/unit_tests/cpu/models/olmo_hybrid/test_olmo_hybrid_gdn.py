# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The packed chunked delta rule and convolution against step-by-step references."""

import unittest

import torch
import torch.nn.functional as F

from torchtitan.models.common.attention.gdn import GDNKernel
from torchtitan.models.olmo_hybrid.gdn import chunked_delta_rule, OlmoHybridInnerGDN

# Boundaries inside a chunk and on a chunk edge, a document spanning several
# chunks, documents shorter than the conv kernel, empty ones, and trailing padding.
LENGTHS = (5, 59, 200, 0, 1, 2, 40)
OFFSETS = [0, 5, 64, 264, 264, 265, 267, 307]
TOKENS = 320


def _documents():
    ids = [i for i, n in enumerate(LENGTHS) for _ in range(n)]
    return torch.tensor(ids + [len(LENGTHS)] * (TOKENS - len(ids)))


def _step_by_step(q, k, v, g, beta, documents):
    state = v.new_zeros(v.shape[1], k.shape[-1], v.shape[-1])
    outputs = []
    for t in range(v.shape[0]):
        if t == 0 or documents[t] != documents[t - 1]:
            state = torch.zeros_like(state)
        groups = v.shape[1] // q.shape[1]
        qt, kt = (x[t].repeat_interleave(groups, 0) for x in (q, k))
        state = state * g[t].exp()[:, None, None]
        residual = v[t] - torch.einsum("hkv,hk->hv", state, kt)
        state = state + torch.einsum("hk,hv->hkv", kt, beta[t, :, None] * residual)
        outputs.append(torch.einsum("hkv,hk->hv", state, qt))
    return torch.stack(outputs)


class TestOlmoHybridGDN(unittest.TestCase):
    def test_delta_rule_matches_step_by_step(self):
        torch.manual_seed(0)
        q = F.normalize(torch.randn(TOKENS, 2, 6).double(), dim=-1)
        k = F.normalize(torch.randn(TOKENS, 2, 6).double(), dim=-1)
        v = torch.randn(TOKENS, 4, 10).double()
        g = -torch.rand(TOKENS, 4).double() * 0.3
        beta = torch.rand(TOKENS, 4).double() * 2
        inputs = [x.requires_grad_(True) for x in (q, k, v, g, beta)]
        weight = torch.randn(TOKENS, 4, 10).double()
        results = []
        for op in (chunked_delta_rule, _step_by_step):
            out = op(*inputs, _documents())
            (out * weight).sum().backward()
            results.append([out, *[x.grad.clone() for x in inputs]])
            for x in inputs:
                x.grad = None
        for got, want in zip(*results, strict=True):
            torch.testing.assert_close(got, want, rtol=1e-8, atol=1e-10)

    def test_packed_convolution_matches_each_document(self):
        torch.manual_seed(0)
        inner = OlmoHybridInnerGDN.Config(
            conv_kernel_size=4, kernel=GDNKernel.Config()
        ).build()
        x, weight = torch.randn(TOKENS, 8), torch.randn(8, 1, 4)
        offsets = torch.tensor(OFFSETS, dtype=torch.int32)
        got = inner.short_convolution(x, weight, cu_seqlens=offsets, routing=None)
        for begin, end in zip(OFFSETS, OFFSETS[1:]):
            if begin == end:
                continue
            alone = inner.short_convolution(
                x[begin:end], weight, cu_seqlens=None, routing=None
            )
            torch.testing.assert_close(got[begin:end], alone)


if __name__ == "__main__":
    unittest.main()
