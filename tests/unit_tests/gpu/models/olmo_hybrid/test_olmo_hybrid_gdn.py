# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""OLMo Hybrid's Gated DeltaNet core on a GPU, packed, at 96/192 head widths.

On NVIDIA this runs the zero-padded fused kernel, on ROCm the chunked fallback.
"""

import unittest

import torch

from torchtitan.models.common.attention.gdn import GDNKernel
from torchtitan.models.olmo_hybrid.gdn import OlmoHybridInnerGDN


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestOlmoHybridGDNKernel(unittest.TestCase):
    def test_bf16_forward_and_gradients_match_fp32_cpu(self):
        torch.manual_seed(0)
        inner = OlmoHybridInnerGDN.Config(
            conv_kernel_size=4, kernel=GDNKernel.Config(), beta_scale=2.0
        ).build()
        lengths = (70, 1, 130, 55)
        offsets = torch.tensor([0, 70, 71, 201, 256], dtype=torch.int32)
        tokens, heads = sum(lengths), 6
        inputs = [torch.randn(tokens, heads, d).bfloat16() for d in (96, 96, 192)]
        inputs += [-torch.rand(tokens, heads) * 0.1, torch.rand(tokens, heads) * 2]
        weight = torch.randn(tokens, heads, 192)

        def run(device, dtypes):
            leaves = [
                t.detach().to(device, dtype, copy=True).requires_grad_(True)
                for t, dtype in zip(inputs, dtypes, strict=True)
            ]
            out = inner.gdn_core(*leaves, cu_seqlens=offsets.to(device), routing=None)
            (out.float() * weight.to(device)).sum().backward()
            return [out.float().cpu(), *[t.grad.float().cpu() for t in leaves]]

        reference = run("cpu", [torch.float32] * 5)
        got = run("cuda", [torch.bfloat16] * 3 + [torch.float32] * 2)
        for result, want in zip(got, reference, strict=True):
            error = (result - want).norm() / want.norm()
            self.assertLess(error.item(), 2e-2)


if __name__ == "__main__":
    unittest.main()
