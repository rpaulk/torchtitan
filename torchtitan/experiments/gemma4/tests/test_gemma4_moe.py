# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma4MoE on RoutedExperts vs a plain per-expert loop with experts in the weights' dtype (HF's computation)."""

import pytest
import torch
import torch.nn.functional as F

from torchtitan.config.parallelism import ParallelismConfig

from torchtitan.experiments.gemma4 import build_model_config
from torchtitan.experiments.gemma4.state_dict_adapter import Gemma4StateDictAdapter

DIM, HIDDEN, EXPERTS, TOP_K = 64, 32, 8, 2
HF_PREFIX = "model.language_model.layers.0."
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _build_moe(device):
    cfg = build_model_config(
        "debugmodel_moe",
        parallelism=ParallelismConfig(),
        attn_backend="sdpa",
        seq_len=64,
    )
    moe_cfg = cfg.layers[0].moe
    moe = moe_cfg.build()
    moe.init_states()
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in moe.parameters():
            noise = torch.randn(p.shape, generator=generator)
            p.copy_(noise * 0.2 + (1.0 if p.dim() == 1 else 0.0))
        # Spread the routing so different tokens pick different experts.
        moe.gate.weight.mul_(10)
    return cfg, moe.to(device)


def _loop_reference(moe, x, residual, gate_up_proj, down_proj):
    """HF Gemma4TextExperts, with the routed outputs summed in float32."""
    weights, index = moe.route(residual)
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e in torch.unique(index).tolist():
        tok, slot = torch.where(index == e)
        gate_up = F.linear(x[tok], gate_up_proj[e])
        gate, up = gate_up.chunk(2, dim=-1)
        y = F.linear(F.gelu(gate, approximate="tanh") * up, down_proj[e])
        out = out.index_add(0, tok, (y * weights[tok, slot, None]).float())
    return out.to(x.dtype), index


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tokens", [1, 3, 200])
@pytest.mark.parametrize("device", DEVICES)
def test_matches_per_expert_loop(device, tokens, dtype):
    """Outputs and every gradient. 1 and 3 tokens leave experts without tokens."""
    _, moe = _build_moe(device)
    moe.to(dtype)
    generator = torch.Generator().manual_seed(1)

    def rand():
        return torch.randn(tokens, DIM, generator=generator).to(device, dtype)

    x, residual, target = rand(), rand(), rand()
    w13 = moe.routed_experts.w13.weight
    w2 = moe.routed_experts.w2.weight

    def run(forward):
        xg, rg = x.clone().requires_grad_(), residual.clone().requires_grad_()
        out = forward(xg, rg)
        (out.float() * target.float()).sum().backward()
        grads = {"x": xg.grad, "residual": rg.grad}
        grads.update({name: p.grad for name, p in moe.named_parameters()})
        moe.zero_grad(set_to_none=True)
        return out.detach(), grads

    out, grads = run(moe)
    # The reference reads HF's [E, 2F, D] view of the same parameter.
    ref_out, ref_grads = run(
        lambda a, b: _loop_reference(moe, a, b, w13.flatten(1, 2), w2)[0]
    )

    assert out.dtype == dtype
    # In bf16, GEMMs over different row counts may round differently.
    bound = 1e-4 if dtype == torch.float32 else 2e-2
    tolerance = {"rtol": bound, "atol": bound}
    torch.testing.assert_close(out, ref_out, **tolerance)
    assert set(grads) == set(ref_grads)
    for name, ref in ref_grads.items():
        scale = ref.abs().max().item()
        assert scale > 0, name
        torch.testing.assert_close(
            grads[name].float() / scale,
            ref.float() / scale,
            msg=name,
            **tolerance,
        )


def test_unrouted_experts_get_zero_grad():
    _, moe = _build_moe("cpu")
    x = torch.randn(1, DIM)
    moe(x, x).sum().backward()
    _, index = moe.route(x)
    unrouted = sorted(set(range(EXPERTS)) - set(index.flatten().tolist()))
    assert len(unrouted) == EXPERTS - TOP_K
    for p in (moe.routed_experts.w13.weight, moe.routed_experts.w2.weight):
        assert torch.count_nonzero(p.grad[unrouted]) == 0
        assert torch.count_nonzero(p.grad) > 0


def test_hf_roundtrip():
    """HF -> native -> HF is bitwise, and gate is HF's first half of gate_up_proj."""
    cfg, moe = _build_moe("cpu")
    adapter = Gemma4StateDictAdapter(cfg, None)
    generator = torch.Generator().manual_seed(2)
    shapes = {
        "router.proj.weight": (EXPERTS, DIM),
        "router.scale": (DIM,),
        "router.per_expert_scale": (EXPERTS,),
        "experts.gate_up_proj": (EXPERTS, 2 * HIDDEN, DIM),
        "experts.down_proj": (EXPERTS, DIM, HIDDEN),
    }
    hf = {
        HF_PREFIX + k: torch.randn(s, generator=generator).bfloat16()
        for k, s in shapes.items()
    }
    native = adapter.from_hf(hf)
    gate_up = hf[HF_PREFIX + "experts.gate_up_proj"]
    w13 = native["layers.0.moe.routed_experts.w13.weight"]
    assert torch.equal(w13[:, 0], gate_up[:, :HIDDEN])
    assert torch.equal(w13[:, 1], gate_up[:, HIDDEN:])
    moe.bfloat16().load_state_dict(
        {k.removeprefix("layers.0.moe."): v for k, v in native.items()}, strict=True
    )
    exported = adapter.to_hf(native)
    assert set(exported) == set(hf)
    for k, v in hf.items():
        assert exported[k].dtype == v.dtype
        assert torch.equal(exported[k], v), k
