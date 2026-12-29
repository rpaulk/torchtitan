# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""OLMo Hybrid: tiny random HF model vs ours, packed documents and the round trip."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import (
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.models.olmo_hybrid import build_model_config, OlmoHybridModel
from torchtitan.models.olmo_hybrid.flavors import make_model_config
from safetensors.torch import save_file
from transformers import OlmoHybridConfig, OlmoHybridForCausalLM

# A copy of the released config.json.
RELEASED = Path(__file__).parent / "configs" / "Olmo-Hybrid-7B"
SEQ, VOCAB = 80, 128


def _tiny(**overrides) -> dict:
    """The released config.json, shrunk. 80 tokens span two 64-token chunks."""
    hf = json.loads((RELEASED / "config.json").read_text())
    hf.update(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=4,
        layer_types=["linear_attention", "full_attention"] * 2,
        num_attention_heads=4,
        num_key_value_heads=4,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=12,
        linear_value_head_dim=24,
        max_position_embeddings=SEQ,
        pad_token_id=0,
        eos_token_id=1,
    )
    hf.update(overrides)
    return hf


def _pair(cfg_dict: dict):
    """The HF model and ours holding its weights."""
    torch.manual_seed(0)
    kwargs = {k: v for k, v in cfg_dict.items() if k != "dtype"}
    hf = OlmoHybridForCausalLM(
        OlmoHybridConfig(**kwargs, attn_implementation="sdpa")
    ).eval()
    with torch.no_grad():
        for name, p in hf.named_parameters():
            # Initial values such as ones hide mistakes, and HF's decays of up to
            # exp(16) leave a tiny model with no recurrent state to compare.
            if "norm" in name:
                p.uniform_(0.5, 1.5)
            elif name.endswith("A_log"):
                p.uniform_(-2.0, 1.0)
            elif name.endswith("dt_bias"):
                p.uniform_(-3.0, 0.0)
    cfg = make_model_config(cfg_dict, seq_len=SEQ, parallelism=ParallelismConfig())
    model = cfg.build()
    model.init_states()
    adapter = OlmoHybridModel.state_dict_adapter_cls(cfg, None)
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


def _by_released_name(tensors: dict, name: str) -> torch.Tensor:
    """``tensors[name]``, merging the released convolutions for HF's ``conv1d``."""
    if not name.endswith("linear_attn.conv1d.weight"):
        return tensors[name]
    return torch.cat(
        [tensors[name.replace("conv1d", f"{p}_conv1d")] for p in "qkv"]
    )


def _full_layers(model):
    return [
        layer.attention
        for layer in model.layers.values()
        if hasattr(layer.attention, "rope")
    ]


def _use_causal_attention(model) -> None:
    for attention in _full_layers(model):
        attention.inner_attention = _CausalAttention()


def _ours(model, ids, positions):
    return model(ids, positions, model._get_attention_metadata(positions))


def _ours_causal(model, ids, positions):
    """One document only."""
    metadata = model._get_attention_metadata(positions)
    metadata[_CausalAttention] = None
    return model(ids, positions, metadata)


class TestOlmoHybrid(unittest.TestCase):
    def test_released_settings(self):
        cfg = build_model_config(
            "7B", parallelism=ParallelismConfig(), hf_assets_path=str(RELEASED)
        )
        self.assertEqual(cfg.max_context_length, 65536)
        self.assertEqual(len(cfg.layers), 32)
        full = [i for i, x in enumerate(cfg.layers) if hasattr(x.attention, "rope")]
        self.assertEqual(full, list(range(3, 32, 4)))
        attention = cfg.layers[3].attention
        self.assertIsNone(attention.rope)
        self.assertEqual((attention.n_heads, attention.head_dim), (30, 128))
        gdn = cfg.layers[0].attention
        self.assertEqual(
            (gdn.n_key_heads, gdn.n_heads, gdn.key_head_dim, gdn.value_head_dim),
            (30, 30, 96, 192),
        )
        self.assertEqual(gdn.inner_attention.beta_scale, 2.0)
        self.assertEqual(gdn.norm.eps, 1e-5)
        with torch.device("meta"):
            model = cfg.build()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 7_430_870_688)
        with self.assertRaisesRegex(ValueError, "hf_assets_path"):
            build_model_config("7B", parallelism=ParallelismConfig())
        with self.assertRaisesRegex(ValueError, "exceeds max context"):
            build_model_config(
                "7B",
                parallelism=ParallelismConfig(),
                hf_assets_path=str(RELEASED),
                seq_len=65537,
            )

    def test_missing_rope_parameters_mean_no_rope(self):
        # Think-SFT writes null; transformers would fill in rope_theta 10000.
        for rope in (None, {"rope_theta": None}):
            with self.subTest(rope=rope):
                cfg = make_model_config(
                    _tiny(rope_parameters=rope),
                    seq_len=SEQ,
                    parallelism=ParallelismConfig(),
                )
                self.assertIsNone(cfg.layers[1].attention.rope)

    def test_unsupported_settings_raise(self):
        for overrides in (
            {"attention_bias": True},
            {"attention_dropout": 0.1},
            {"hidden_act": "gelu"},
            {"rope_parameters": {"rope_theta": 1e4, "rope_type": "yarn"}},
        ):
            with self.subTest(overrides), self.assertRaises(NotImplementedError):
                make_model_config(
                    _tiny(**overrides), seq_len=SEQ, parallelism=ParallelismConfig()
                )

    def test_logits_gradients_and_round_trip_match_hf(self):
        variants = {
            "released": {},
            "rope": {
                "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}
            },
            "positive_eigenvalues": {"linear_allow_neg_eigval": False},
            "grouped_heads": {"num_key_value_heads": 2, "linear_num_key_heads": 2},
            "kernel_2": {"linear_conv_kernel_dim": 2},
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
        _use_causal_attention(model)
        (_ours_causal(model, ids, positions) * weight).sum().backward()
        grads = adapter.to_hf({n: p.grad for n, p in model.named_parameters()})
        for name, p in hf.named_parameters():
            got, want = _by_released_name(grads, name), p.grad
            # HF's decays spread gradients over orders of magnitude.
            self.assertLess((got - want).norm() / want.norm(), 1e-4, name)

        # An export in the released layout loads back into HF, strictly.
        back = adapter.to_hf(dict(model.state_dict()))
        self.assertIn("model.layers.0.linear_attn.q_conv1d.weight", back)
        self.assertIn("model.layers.0.input_layernorm.weight", back)
        self._check_hf_loads(hf, back, ids, ref)
        reloaded = adapter.from_hf(dict(back))
        for name, value in model.state_dict().items():
            torch.testing.assert_close(reloaded[name], value, rtol=0, atol=0)

    def _check_hf_loads(self, hf, state_dict, ids, expected):
        with tempfile.TemporaryDirectory() as folder:
            hf.config.save_pretrained(folder)
            save_file(
                {n: t.clone() for n, t in state_dict.items()},
                Path(folder) / "model.safetensors",
                metadata={"format": "pt"},
            )
            loaded, info = OlmoHybridForCausalLM.from_pretrained(
                folder,
                dtype=torch.float32,
                attn_implementation="sdpa",
                output_loading_info=True,
            )
        self.assertFalse(info["missing_keys"])
        self.assertFalse(info["unexpected_keys"])
        with torch.no_grad():
            got = loaded.eval()(input_ids=ids[None], use_cache=False).logits[0]
        torch.testing.assert_close(got, expected.detach(), rtol=0, atol=0)

    def test_packed_documents_equal_each_alone(self):
        hf, model, _ = _pair(_tiny())
        # Across a chunk edge, and documents shorter than the conv kernel.
        lengths = (5, 3, 62, 1, 2, 7)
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
                _use_causal_attention(model)
                ids = torch.randint(1, VOCAB, (SEQ,))
                positions = torch.arange(SEQ)
                _ours_causal(model, ids, positions).sum().backward()
                expected = {n: p.grad for n, p in model.named_parameters()}
                model.zero_grad(set_to_none=True)
                policy().apply(model)
                _ours_causal(model, ids, positions).sum().backward()
                for name, p in model.named_parameters():
                    torch.testing.assert_close(p.grad, expected[name], msg=name)

    def test_init_matches_hf_ranges(self):
        cfg = make_model_config(
            _tiny(), seq_len=SEQ, parallelism=ParallelismConfig()
        )
        model = cfg.build()
        model.init_states()
        gdn = model.layers["0"].attention
        self.assertTrue((gdn.A_log.exp() <= 16.0).all())
        dt = torch.nn.functional.softplus(gdn.dt_bias)
        self.assertTrue(((dt >= 1e-4) & (dt <= 0.1001)).all())


if __name__ == "__main__":
    unittest.main()
