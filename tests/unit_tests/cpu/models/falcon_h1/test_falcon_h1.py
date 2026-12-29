# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Falcon-H1: tiny random HF model vs ours, packed documents and the round trip."""

import json
import unittest
from pathlib import Path

import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import (
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.models.falcon_h1 import build_model_config, FalconH1Model
from torchtitan.models.falcon_h1.flavors import make_model_config
from torchtitan.models.falcon_h1.mamba import ssd_scan
from transformers import FalconH1Config, FalconH1ForCausalLM

# A copy of the released config.json.
RELEASED = Path(__file__).parent / "configs" / "Falcon-H1-1.5B-Base"
SEQ, VOCAB, CHUNK = 40, 128, 8


def _tiny(**overrides) -> dict:
    """The released config.json, shrunk. Multipliers are kept."""
    hf = json.loads((RELEASED / "config.json").read_text())
    hf.update(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        mamba_d_ssm=48,
        mamba_n_heads=4,
        mamba_d_head=12,
        mamba_d_state=16,
        mamba_chunk_size=CHUNK,
        max_position_embeddings=SEQ,
        # The released theta of 1e11 barely rotates an 8-wide head.
        rope_theta=10000.0,
    )
    hf.update(overrides)
    return hf


def _pair(cfg_dict: dict):
    """The HF model and ours holding its weights."""
    torch.manual_seed(0)
    skipped = ("torch_dtype", "rope_scaling")
    kwargs = {k: v for k, v in cfg_dict.items() if k not in skipped}
    hf = FalconH1ForCausalLM(
        FalconH1Config(**kwargs, attn_implementation="sdpa")).eval(
    )
    # Initial values such as ones hide mistakes.
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "norm" in name or name.endswith(("mamba.D", "dt_bias", "A_log")):
                p.uniform_(0.5, 1.5)
    cfg = make_model_config(cfg_dict, seq_len=SEQ, parallelism=ParallelismConfig())
    model = cfg.build()
    model.init_states()
    adapter = FalconH1Model.state_dict_adapter_cls(cfg, None)
    missing, unexpected = model.load_state_dict(
        adapter.from_hf(dict(hf.state_dict())), strict=False
    )
    assert not unexpected, unexpected
    assert not [n for n in missing if n in dict(model.named_parameters())], missing
    return hf, model.eval(), adapter


class _CausalAttention(torch.nn.Module):
    """FlexAttention has no CPU backward; gradients use this causal SDPA instead."""

    def forward(self, q, k, v, *, attention_metadata, scale, enable_gqa):
        del attention_metadata
        q, k, v = (t.transpose(0, 1) for t in (q, k, v))
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa
        ).transpose(0, 1)


def _ours(model, ids, positions):
    return model(ids, positions, model._get_attention_metadata(positions))


def _ours_causal(model, ids, positions):
    """One document only; the metadata is unused."""
    return model(ids, positions, {_CausalAttention: None})


class TestFalconH1(unittest.TestCase):
    def test_released_settings(self):
        cfg = build_model_config(
            "1.5B", parallelism=ParallelismConfig(), hf_assets_path=str(RELEASED)
        )
        self.assertEqual(len(cfg.layers), 24)
        self.assertEqual(cfg.max_context_length, 131072)
        layer = cfg.layers[0]
        self.assertEqual(
            (layer.attention.n_heads, layer.attention.n_kv_heads),
            (8, 2),
        )
        self.assertEqual(layer.attention.head_dim, 128)
        self.assertEqual(layer.attention.rope.theta, 1e11)
        self.assertEqual(layer.mamba.in_proj.out_features, 6704)
        self.assertEqual(layer.mamba.chunk_size, 128)
        self.assertFalse(layer.mamba.norm.norm_before_gate)
        with torch.device("meta"):
            model = cfg.build()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1_554_859_392)
        with self.assertRaisesRegex(ValueError, "hf_assets_path"):
            build_model_config("1.5B", parallelism=ParallelismConfig())
        with self.assertRaisesRegex(ValueError, "exceeds max context"):
            build_model_config(
                "1.5B",
                parallelism=ParallelismConfig(),
                hf_assets_path=str(RELEASED),
                seq_len=131073,
            )

    def test_released_sizes(self):
        # Parameter counts of the released checkpoints' safetensors headers.
        sizes = {
            "90M": ("Falcon-H1-Tiny-90M-Base", 91_131_072),
            "100M": ("Falcon-H1-Tiny-Multilingual-100M-Base", 107_908_288),
            "0.5B": ("Falcon-H1-0.5B-Base", 521_411_104),
            "3B": ("Falcon-H1-3B-Base", 3_149_387_264),
            "7B": ("Falcon-H1-7B-Instruct", 7_585_654_880),
            "34B": ("Falcon-H1-34B-Base", 33_642_516_224),
        }
        for flavor, (folder, count) in sizes.items():
            with self.subTest(flavor), torch.device("meta"):
                cfg = build_model_config(
                    flavor,
                    parallelism=ParallelismConfig(),
                    hf_assets_path=str(RELEASED.parent / folder),
                    seq_len=16,
                )
                model = cfg.build()
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)

    def test_logits_gradients_and_round_trip_match_hf(self):
        variants = {
            "released": {},
            "norm_before_gate_and_groups": {
                "mamba_norm_before_gate": True,
                "mamba_n_groups": 2,
            },
            "no_mamba_norm": {"mamba_rms_norm": False},
            "tied": {"tie_word_embeddings": True},
        }
        for name, overrides in variants.items():
            with self.subTest(name):
                self._check(_tiny(**overrides))

    def _check(self, cfg_dict):
        hf, model, adapter = _pair(cfg_dict)
        # Token 0 is the pad token, whose embedding row gets no gradient.
        ids = torch.randint(0, VOCAB, (SEQ,))
        ids[3] = 0
        positions = torch.arange(SEQ)
        ref = hf(input_ids=ids[None], use_cache=False).logits[0]
        with torch.no_grad():
            out = _ours(model, ids, positions)
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

        weight = torch.randn_like(ref)
        (ref * weight).sum().backward()
        flex = [layer.attention.inner_attention for layer in model.layers.values()]
        for layer in model.layers.values():
            layer.attention.inner_attention = _CausalAttention()
        (_ours_causal(model, ids, positions) * weight).sum().backward()
        for layer, inner in zip(model.layers.values(), flex, strict=True):
            layer.attention.inner_attention = inner
        grads = adapter.to_hf({n: p.grad for n, p in model.named_parameters()})
        for name, p in hf.named_parameters():
            torch.testing.assert_close(
                grads[name], p.grad, rtol=1e-4, atol=1e-5, msg=name
            )

        back = adapter.to_hf(dict(model.state_dict()))
        # A tied lm_head is exported once, as the embedding.
        dropped = {"lm_head.weight"} if cfg_dict["tie_word_embeddings"] else set()
        self.assertEqual(set(back), set(hf.state_dict()) - dropped)
        for name, value in back.items():
            torch.testing.assert_close(value, hf.state_dict()[name], rtol=0, atol=0)

    def test_packed_documents_equal_each_alone(self):
        hf, model, _ = _pair(_tiny())
        # Boundaries inside a chunk, on a chunk edge, a document spanning several
        # chunks, and documents shorter than the conv kernel.
        lengths = (5, 3, 20, 1, 2, 9)
        ids = torch.randint(1, VOCAB, (sum(lengths),))
        positions = torch.cat([torch.arange(n) for n in lengths])
        with torch.no_grad():
            packed = _ours(model, ids, positions).split(lengths)
            for tokens, got in zip(ids.split(lengths), packed, strict=True):
                alone = hf(input_ids=tokens[None], use_cache=False).logits[0]
                torch.testing.assert_close(got, alone, rtol=1e-4, atol=1e-5)

    def test_activation_remat_keeps_gradients(self):
        for policy in (DefaultActivationRematConfig, FullActivationRematConfig):
            with self.subTest(policy.__name__):
                _, model, _ = _pair(_tiny())
                for layer in model.layers.values():
                    layer.attention.inner_attention = _CausalAttention()
                ids = torch.randint(1, VOCAB, (SEQ,))
                positions = torch.arange(SEQ)
                _ours_causal(model, ids, positions).sum().backward()
                expected = {n: p.grad for n, p in model.named_parameters()}
                model.zero_grad(set_to_none=True)
                policy().apply(model)
                _ours_causal(model, ids, positions).sum().backward()
                for name, p in model.named_parameters():
                    torch.testing.assert_close(p.grad, expected[name], msg=name)

    def test_scan_matches_step_by_step_recurrence(self):
        torch.manual_seed(0)
        t, h, p, n = 29, 4, 3, 5
        x, dt = torch.randn(t, h, p), torch.rand(t, h)
        a, d = -torch.rand(h), torch.randn(h)
        b, c = torch.randn(t, 2, n), torch.randn(t, 2, n)
        doc = torch.tensor([1] * 6 + [2] * 2 + [3] * 17 + [4] * 4)
        state = torch.zeros(h, p, n)
        expected = []
        for i in range(t):
            if i == 0 or doc[i] != doc[i - 1]:
                state = torch.zeros_like(state)
            bi = b[i].repeat_interleave(2, 0)
            state = state * torch.exp(a * dt[i])[:, None, None]
            state = state + dt[i, :, None, None] * bi[:, None] * x[i, :, :, None]
            ci = c[i].repeat_interleave(2, 0)
            expected.append(torch.einsum("hpn,hn->hp", state, ci) + d[:, None] * x[i])
        out = ssd_scan(x, dt, a, b, c, d, doc, chunk_size=CHUNK)
        torch.testing.assert_close(out, torch.stack(expected), rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
