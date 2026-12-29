# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Granite: tiny random HF model vs ours, and the adapter round trip."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.granite import build_model_config, GraniteModel
from transformers import GraniteConfig, GraniteForCausalLM


# Copy of the released config.json.
CONFIG_DIR = Path(__file__).parent / "configs" / "granite-4.2-3b"


class _CausalSDPA(torch.nn.Module):
    """Causal kernel for gradients: flex and varlen have no CPU backward."""

    def forward(self, q, k, v, *, attention_metadata, scale, enable_gqa):
        q, k, v = (t.transpose(0, 1)[None] for t in (q, k, v))
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa
        )
        return out[0].transpose(0, 1)


def _released() -> dict:
    return json.loads((CONFIG_DIR / "config.json").read_text())


def _build(hf: dict, **kwargs):
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "config.json").write_text(json.dumps(hf))
        return build_model_config(
            "4.2-3B", parallelism=ParallelismConfig(), hf_assets_path=tmp, **kwargs
        )


class TestGranite(unittest.TestCase):
    def test_released_flavor(self):
        cfg = build_model_config(
            "4.2-3B", parallelism=ParallelismConfig(), hf_assets_path=str(CONFIG_DIR)
        )
        self.assertEqual(len(cfg.layers), 40)
        attn = cfg.layers[0].attention
        self.assertEqual((attn.n_heads, attn.n_kv_heads, attn.head_dim), (40, 8, 64))
        self.assertEqual(attn.attention_multiplier, 0.015625)
        self.assertEqual(attn.rope.theta, 10_000_000)
        self.assertEqual((cfg.dim, cfg.vocab_size), (2560, 100352))
        self.assertEqual(cfg.max_context_length, 131072)
        self.assertEqual(cfg.tok_embeddings.padding_idx, 100257)
        self.assertFalse(cfg.enable_weight_tying)

    def test_released_sizes(self):
        # Parameter counts of the released checkpoints' safetensors headers.
        sizes = {
            "4.2-8B": ("granite-4.2-8b", 8_791_592_960, 1e7),
            "4.2-30B": ("granite-4.2-30b", 29_276_770_304, 5e7),
        }
        for flavor, (folder, count, theta) in sizes.items():
            with self.subTest(flavor), torch.device("meta"):
                cfg = build_model_config(
                    flavor,
                    parallelism=ParallelismConfig(),
                    hf_assets_path=str(CONFIG_DIR.parent / folder),
                    seq_len=16,
                )
                model = cfg.build()
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                self.assertEqual(cfg.layers[0].attention.rope.theta, theta)

    def test_config_errors(self):
        with self.assertRaisesRegex(ValueError, "hf_assets_path"):
            build_model_config("4.2-3B", parallelism=ParallelismConfig())
        with self.assertRaisesRegex(ValueError, "exceeds max context"):
            _build(_released(), seq_len=131073)
        for key, value in (("attention_bias", True), ("mlp_bias", True)):
            with self.assertRaisesRegex(NotImplementedError, key):
                _build(_released() | {key: value})

    def test_transformers5_rope_parameters(self):
        released = _released()
        saved = GraniteConfig.from_dict(dict(released)).to_dict()
        self.assertEqual(
            _build(released).layers[0].attention.rope,
            _build(saved).layers[0].attention.rope,
        )

    def _check_against_hf(self, *, tie: bool, pad: int, **scalars):
        torch.manual_seed(0)
        seq, vocab = 40, 128
        hf_config = GraniteConfig(
            vocab_size=vocab,
            hidden_size=64,
            intermediate_size=96,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=seq,
            pad_token_id=pad,
            rope_parameters={"rope_type": "default", "rope_theta": 10_000.0},
            tie_word_embeddings=tie,
            attn_implementation="sdpa",
            dtype=torch.float32,
            **scalars,
        )
        hf = GraniteForCausalLM(hf_config).float().eval()
        # Ones-initialized norms would hide a mistake.
        with torch.no_grad():
            for name, p in hf.named_parameters():
                if "norm" in name:
                    p.uniform_(0.5, 1.5)

        cfg = _build(json.loads(json.dumps(hf_config.to_dict())), attn_backend="flex")
        adapter = GraniteModel.state_dict_adapter_cls(cfg, None)
        model = cfg.build()
        model.init_states()
        weights_only = dict(hf.state_dict())
        if tie:
            # Tied checkpoints on disk have no lm_head.weight.
            del weights_only["lm_head.weight"]
        model.load_state_dict(adapter.from_hf(weights_only))
        model.eval()

        ids = torch.randint(0, vocab, (seq,))
        ids[3] = pad
        positions = torch.arange(seq)
        metadata = model._get_attention_metadata(positions)
        ref = hf(input_ids=ids[None], use_cache=False).logits[0]
        with torch.no_grad():
            flex = model(ids, positions, metadata)
        torch.testing.assert_close(flex, ref, rtol=1e-4, atol=1e-5)

        for layer in model.layers.values():
            layer.attention.inner_attention = _CausalSDPA()
        out = model(ids, positions, metadata)
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

        # Gradients, including the pad row (zero through the embedding in HF).
        weights = torch.randn_like(ref.detach())
        (out * weights).sum().backward()
        (ref * weights).sum().backward()
        ours = adapter.to_hf({n: p.grad for n, p in model.named_parameters()})
        theirs = {n: p.grad for n, p in hf.named_parameters()}
        self.assertEqual(set(ours), set(theirs))
        for name, grad in theirs.items():
            torch.testing.assert_close(ours[name], grad, rtol=1e-4, atol=1e-5)

        back = adapter.to_hf(dict(model.state_dict()))
        expected = dict(hf.state_dict())
        if tie:
            expected.pop("lm_head.weight")
        self.assertEqual(set(back), set(expected))
        for name, value in expected.items():
            torch.testing.assert_close(back[name], value, rtol=0, atol=0)

    def test_matches_hf_instruct_style(self):
        """Granite 4.2: unit multipliers, separate lm_head."""
        self._check_against_hf(tie=False, pad=5, attention_multiplier=1 / 16)

    def test_matches_hf_base_style(self):
        """Granite 4.1 base: non-unit multipliers and tied embeddings."""
        self._check_against_hf(
            tie=True,
            pad=5,
            attention_multiplier=0.03,
            embedding_multiplier=12.0,
            residual_multiplier=0.22,
            logits_scaling=10.0,
        )


if __name__ == "__main__":
    unittest.main()
