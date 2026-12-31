# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Logit parity of the native Gemma 4 model with transformers Gemma4ForCausalLM (CPU fp32).

Random HF weights go through Gemma4StateDictAdapter.from_hf into the native model; the
same tokens must give the same logits. Covers the debugmodel (dense, PLE, KV sharing,
double-wide MLP) and debugmodel_moe (MoE, K-as-V) flavors.
"""

import pytest
import torch

from torchtitan.config.parallelism import ParallelismConfig

from torchtitan.models.gemma4 import build_model_config
from torchtitan.models.gemma4.flavors import _FLAVOR_SPECS, layer_types
from torchtitan.models.gemma4.state_dict_adapter import Gemma4StateDictAdapter

transformers = pytest.importorskip("transformers")
from transformers import Gemma4ForCausalLM, Gemma4TextConfig  # noqa: E402


def _hf_config(flavor: str) -> Gemma4TextConfig:
    s = _FLAVOR_SPECS[flavor]
    types = [
        "full_attention" if t == "global" else "sliding_attention"
        for t in layer_types(s["n_layers"], s.get("global_every", 6))
    ]
    moe = bool(s.get("num_experts"))
    return Gemma4TextConfig(
        vocab_size=s.get("vocab_size", 262144),
        vocab_size_per_layer_input=s.get("vocab_size", 262144),
        hidden_size=s["dim"],
        intermediate_size=s["hidden_dim"],
        num_hidden_layers=s["n_layers"],
        num_attention_heads=s["n_heads"],
        num_key_value_heads=s["n_kv_heads"],
        num_global_key_value_heads=s.get("global_kv_heads"),
        head_dim=s.get("head_dim", 256),
        global_head_dim=s.get("global_head_dim", 512),
        attention_k_eq_v=s.get("attention_k_eq_v", False),
        sliding_window=s.get("sliding_window", 1024),
        layer_types=types,
        num_kv_shared_layers=s.get("num_kv_shared_layers", 0),
        use_double_wide_mlp=s.get("double_wide_mlp", False),
        hidden_size_per_layer_input=s.get("ple_dim") or 0,
        enable_moe_block=moe,
        num_experts=s.get("num_experts"),
        top_k_experts=s.get("top_k"),
        moe_intermediate_size=s.get("moe_hidden_dim"),
        final_logit_softcapping=s.get("final_logit_softcapping", 30.0),
        hidden_activation="gelu_pytorch_tanh",
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        rope_parameters={
            "full_attention": {
                "rope_type": "proportional",
                "partial_rotary_factor": 0.25,
                "rope_theta": 1_000_000.0,
            },
            "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
        },
        tie_word_embeddings=True,
        attn_implementation="eager",
    )


def _randomize(model: torch.nn.Module) -> None:
    # Non-trivial norm scales / router scales / layer scalars, so mapping mistakes cannot hide.
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(
                torch.randn(p.shape, generator=g) * (0.1 if p.dim() > 1 else 0.2)
                + (1.0 if p.dim() == 1 else 0.0)
            )
        for name, b in model.named_buffers():
            if name.endswith("layer_scalar"):
                b.fill_(0.7)


@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel_moe"])
@pytest.mark.parametrize("seq", [12, 40])  # 40 > sliding window 8: exercises the window
def test_logits_match_hf(flavor, seq):
    torch.manual_seed(0)
    hf = Gemma4ForCausalLM(_hf_config(flavor)).float().eval()
    _randomize(hf)
    native_cfg = build_model_config(
        flavor, parallelism=ParallelismConfig(), attn_backend="sdpa", seq_len=64
    )
    native = native_cfg.build()
    native.init_states()
    adapter = Gemma4StateDictAdapter(native_cfg, None)
    hf_sd = {
        (
            "model.language_model." + k[len("model.") :]
            if k.startswith("model.")
            else k
        ): v
        for k, v in hf.state_dict().items()
    }
    hf_sd = {k: v for k, v in hf_sd.items() if k != "lm_head.weight"}
    missing, unexpected = native.load_state_dict(adapter.from_hf(hf_sd), strict=False)
    assert not unexpected and all("cache" in k or "rope" in k for k in missing), (
        missing,
        unexpected,
    )
    native.eval()
    tokens = torch.randint(0, native_cfg.vocab_size, (1, seq))
    with torch.no_grad():
        ref = hf(input_ids=tokens, use_cache=False).logits
        out = native(tokens)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def test_packed_documents_match_separate_runs():
    """Two documents packed in one sequence (positions restart) == each run alone."""
    cfg = build_model_config(
        "debugmodel", parallelism=ParallelismConfig(), attn_backend="sdpa", seq_len=64
    )
    torch.manual_seed(0)
    m = cfg.build()
    m.init_states()
    m.eval()
    a, b = torch.randint(0, 512, (1, 10)), torch.randint(0, 512, (1, 14))
    with torch.no_grad():
        packed = m(
            torch.cat([a, b], 1),
            positions=torch.cat([torch.arange(10), torch.arange(14)]),
        )
        torch.testing.assert_close(packed[:, :10], m(a), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(packed[:, 10:], m(b), rtol=1e-5, atol=1e-5)


# The released checkpoints are bf16, where the order and precision of rounding show. These compare
# bit for bit with HF run the same way: bf16 weights and inputs, RoPE inv_freq left in fp32.
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _native(flavor: str, device: str):
    cfg = build_model_config(
        flavor, parallelism=ParallelismConfig(), attn_backend="sdpa", seq_len=64
    )
    model = cfg.build()
    model.init_states()
    return cfg, model.to(device).eval()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel_moe"])
def test_norms_match_hf_bitwise_bf16(flavor, device):
    """torch's GPU rms_norm kernel rounds differently from HF's formula in a few values per million."""
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

    _, model = _native(flavor, device)
    norms = {
        (type(m), m.normalized_shape[-1], m.weight is not None): m
        for m in model.modules()
        if isinstance(m, torch.nn.RMSNorm)
    }
    assert norms
    g = torch.Generator().manual_seed(0)
    for (_, dim, affine), norm in norms.items():
        ref = Gemma4RMSNorm(dim, eps=1e-6, with_scale=affine).to(device)
        if affine:
            weight = (torch.randn(dim, generator=g) * 0.2 + 1.0).to(device).bfloat16()
            norm.weight.data = weight
            ref.weight.data = weight.clone()
        x = (torch.randn((1 << 22) // dim, dim, generator=g) * 3).to(device).bfloat16()
        with torch.no_grad():
            assert torch.equal(norm(x), ref(x)), f"{dim=} {affine=}"


@pytest.mark.parametrize("device", DEVICES)
def test_rope_matches_hf_bitwise_bf16(device):
    """HF casts cos/sin to the hidden-state dtype and rotates in it."""
    from transformers.models.gemma4.modeling_gemma4 import (
        apply_rotary_pos_emb,
        Gemma4TextRotaryEmbedding,
    )

    cfg, model = _native("debugmodel", device)
    hf_rope = Gemma4TextRotaryEmbedding(_hf_config("debugmodel")).to(device)
    positions = torch.arange(40, device=device)
    g = torch.Generator().manual_seed(0)
    # Layer 0 is sliding, layer 2 is global (proportional partial RoPE).
    for i, layer_type in ((0, "sliding_attention"), (2, "full_attention")):
        head_dim = cfg.layers[i].attention.rope.dim
        q = torch.randn(40, 4, head_dim, generator=g).to(device).bfloat16()
        cos, sin = hf_rope(q, positions[None], layer_type=layer_type)
        ref = apply_rotary_pos_emb(q[None], cos, sin, unsqueeze_dim=2)[0]
        out = model.layers[str(i)].attention.rope(q, None, positions)
        assert torch.equal(out, ref), layer_type


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel_moe"])
@pytest.mark.parametrize("seq", [6, 40])  # 6 < sliding window 8: HF drops the mask there too
def test_bf16_logits_match_hf_bitwise(flavor, device, seq):
    torch.manual_seed(0)
    hf = Gemma4ForCausalLM._from_config(
        _hf_config(flavor), dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    hf = hf.to(device).eval()
    assert {
        b.dtype for n, b in hf.named_buffers() if "inv_freq" in n
    } == {torch.float32}
    _randomize(hf)
    cfg, native = _native(flavor, device)
    hf_sd = {
        (
            "model.language_model." + k[len("model.") :]
            if k.startswith("model.")
            else k
        ): v
        for k, v in hf.state_dict().items()
        if k != "lm_head.weight"
    }
    native.load_state_dict(
        Gemma4StateDictAdapter(cfg, None).from_hf(hf_sd), strict=False
    )
    for p in native.parameters():
        p.data = p.data.bfloat16()
    tokens = torch.randint(0, cfg.vocab_size, (1, seq), device=device)
    with torch.no_grad():
        ref = hf(input_ids=tokens, use_cache=False).logits
        out = native(tokens)
    assert torch.equal(out, ref), f"max diff {float((out.float() - ref.float()).abs().max())}"
