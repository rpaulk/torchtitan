# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Dense FFN matches HF's two-matmul gate/up compute, and the batch-size guard."""

import pytest
import torch
import torch.nn.functional as F

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.gemma4 import build_model_config


def _config(flavor):
    return build_model_config(
        flavor, seq_len=128, parallelism=ParallelismConfig(), attn_backend="sdpa"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_dense_ffn_bitwise_vs_hf_bf16():
    """HF Gemma4TextMLP: down(gelu_tanh(gate(x)) * up(x)) with separate matmuls.

    E2B sizes: one [2F, D] matmul rounds differently from two [F, D] ones.
    """
    torch.manual_seed(0)
    cfg = _config("e2b").layers[0].feed_forward
    with torch.device("cuda"):
        ffn = cfg.build().to(torch.bfloat16)
        x = torch.randn(64, 1536, dtype=torch.bfloat16)
        for p in ffn.parameters():
            torch.nn.init.normal_(p, std=0.02)

    def hf():
        inp = x.detach().clone().requires_grad_()
        w2 = ffn.w2.weight.detach().clone().requires_grad_()
        gate, up = (w.detach().clone().requires_grad_() for w in ffn.w13.weight)
        g = F.gelu(F.linear(inp, gate), approximate="tanh")
        out = F.linear(g * F.linear(inp, up), w2)
        out.float().square().sum().backward()
        return out, inp.grad, torch.stack([gate.grad, up.grad]), w2.grad

    def native():
        inp = x.detach().clone().requires_grad_()
        out = ffn(inp)
        out.float().square().sum().backward()
        return out, inp.grad, ffn.w13.weight.grad, ffn.w2.weight.grad

    for name, a, b in zip(("out", "x", "w13", "w2"), native(), hf()):
        assert torch.equal(a, b), f"{name}: max diff {(a - b).abs().max().item()}"


@pytest.mark.parametrize("batch", [2, 3])
def test_batch_size_over_one_rejected(batch):
    model = _config("debugmodel").build()
    model.init_states()
    with pytest.raises(ValueError, match="batch size"):
        model(torch.zeros(batch, 8, dtype=torch.long))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_rope_cache_bitwise_vs_hf():
    """HF computes inv_freq on the CPU (on load) and cos/sin on the GPU, in fp32.

    The GPU's pow rounds inv_freq differently, which grows with the position.
    """
    cfg = _config("e2b")
    attentions = [layer.attention for layer in cfg.layers]
    for kind, theta, factor in (
        ("sliding", 10_000.0, 1.0),
        ("global", 1_000_000.0, 0.25),
    ):
        attention = next(a for a in attentions if a.layer_type == kind)
        with torch.device("cuda"):
            cache = attention.rope.build().cache
        dim = attention.head_dim
        rotated = int(factor * dim // 2)
        inv_freq = 1.0 / theta ** (torch.arange(0, 2 * rotated, 2).float() / dim)
        inv_freq = F.pad(inv_freq, (0, dim // 2 - rotated))
        t = torch.arange(cache.shape[0], device="cuda").float()
        freqs = t[:, None] * inv_freq.to("cuda")
        angles = torch.cat([freqs, freqs], dim=-1)
        ref = torch.cat([angles.cos(), angles.sin()], dim=-1)
        assert torch.equal(cache, ref), kind
