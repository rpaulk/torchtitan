# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Phi-4: tiny random HF model vs ours, and the adapter round trip."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.phi4 import build_model_config, Phi4Model
from torchtitan.models.phi4.rope import LongRoPE
from transformers import Phi3Config, Phi3ForCausalLM

SEQ, VOCAB, PAD = 40, 128, 5


def _tiny_hf(**kwargs) -> Phi3ForCausalLM:
    torch.manual_seed(0)
    hf = Phi3ForCausalLM(
        Phi3Config(
            vocab_size=VOCAB,
            hidden_size=64,
            intermediate_size=96,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=SEQ,
            original_max_position_embeddings=SEQ,
            pad_token_id=PAD,
            tie_word_embeddings=False,
            attn_implementation="sdpa",
            **kwargs,
        )
    )
    # Ones-initialized norms would hide a mapping mistake.
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
    return hf


class TestPhi4(unittest.TestCase):
    def test_config_is_read_from_config_json(self):
        released = dict(
            hidden_size=5120,
            intermediate_size=17920,
            num_hidden_layers=40,
            num_attention_heads=40,
            num_key_value_heads=10,
            rope_theta=250000,
            rope_scaling=None,
            rms_norm_eps=1e-5,
            initializer_range=0.02,
            max_position_embeddings=16384,
            pad_token_id=100349,
            tie_word_embeddings=False,
            sliding_window=None,
            vocab_size=100352,
        )
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "config.json").write_text(json.dumps(released))
            cfg = build_model_config(
                "14B", parallelism=ParallelismConfig(), hf_assets_path=tmp
            )
        self.assertEqual(len(cfg.layers), 40)
        self.assertEqual(cfg.layers[0].attention.n_kv_heads, 10)
        self.assertEqual(cfg.layers[0].attention.rope.theta, 250000)
        self.assertEqual(cfg.layers[0].feed_forward.w13.out_features, 17920)
        self.assertEqual(cfg.max_context_length, 16384)
        self.assertFalse(cfg.enable_weight_tying)

    def test_requires_hf_assets_path_and_known_flavor(self):
        with self.assertRaisesRegex(ValueError, "hf_assets_path"):
            build_model_config("14B", parallelism=ParallelismConfig())
        with self.assertRaisesRegex(ValueError, "Unknown Phi-4 flavor"):
            build_model_config("9B", parallelism=ParallelismConfig())

    def test_unsupported_settings_are_rejected(self):
        hf = _tiny_hf(resid_pdrop=0.1)
        with tempfile.TemporaryDirectory() as tmp:
            hf.config.save_pretrained(tmp)
            with self.assertRaisesRegex(NotImplementedError, "resid_pdrop"):
                build_model_config(
                    "14B", parallelism=ParallelismConfig(), hf_assets_path=tmp
                )

    def test_logits_and_round_trip_match_hf(self):
        for name, extra in (
            ("released layout", {}),
            ("sliding window", dict(sliding_window=8)),
        ):
            with self.subTest(name):
                self._check(_tiny_hf(**extra))

    def test_partial_longrope_matches_hf(self):
        """Phi-4-mini's RoPE: released top-level keys, short and long factors."""
        head_dim, rotary = 16, 12
        rope = dict(
            type="longrope",
            short_factor=[1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
            long_factor=[2.0, 2.5, 3.0, 3.5, 4.0, 4.5],
        )
        for seq_len in (SEQ // 4, SEQ):
            with self.subTest(seq_len=seq_len):
                hf = _tiny_hf(
                    rope_scaling=dict(rope),
                    partial_rotary_factor=rotary / head_dim,
                    sliding_window=4 * SEQ,
                )
                # The long factors apply past this; HF takes it from the dict.
                hf.config.rope_parameters["original_max_position_embeddings"] = SEQ // 2
                hf = type(hf)(hf.config).eval()
                with torch.no_grad():
                    for name, p in hf.named_parameters():
                        if "norm" in name:
                            p.uniform_(0.5, 1.5)
                self._check(hf, seq_len=seq_len)

    def test_longrope_compiled_matches_eager(self):
        """Compile takes the real-arithmetic path, and picks short or long by position."""
        rope = LongRoPE.Config(
            dim=12,
            max_context_length=SEQ,
            theta=10000.0,
            short_factor=(1.0, 1.1, 1.2, 1.3, 1.4, 1.5),
            long_factor=(2.0, 2.5, 3.0, 3.5, 4.0, 4.5),
            original_seq_len=SEQ // 2,
            attention_scale=1.19,
        ).build()
        compiled = torch.compile(
            lambda q, k, p: rope(q, k, p), backend="aot_eager", fullgraph=True
        )
        torch.manual_seed(0)
        for n in (SEQ // 2, SEQ):
            with self.subTest(n=n):
                q = torch.randn(n, 2, 16, requires_grad=True)
                k = torch.randn(n, 2, 16, requires_grad=True)
                positions = torch.arange(n)
                eager = rope(q, k, positions)
                graph = compiled(q, k, positions)
                torch.testing.assert_close(graph, eager)
                for a, b in zip(
                    torch.autograd.grad(sum(x.square().sum() for x in graph), (q, k)),
                    torch.autograd.grad(sum(x.square().sum() for x in eager), (q, k)),
                ):
                    torch.testing.assert_close(a, b)

    def test_released_mini_config(self):
        released = dict(
            hidden_size=3072,
            intermediate_size=8192,
            num_hidden_layers=32,
            num_attention_heads=24,
            num_key_value_heads=8,
            rope_theta=10000.0,
            partial_rotary_factor=0.75,
            rope_scaling=dict(
                type="longrope", short_factor=[1.0] * 48, long_factor=[2.0] * 48
            ),
            original_max_position_embeddings=4096,
            max_position_embeddings=131072,
            sliding_window=262144,
            rms_norm_eps=1e-5,
            initializer_range=0.02,
            pad_token_id=199999,
            tie_word_embeddings=True,
            vocab_size=200064,
        )
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "config.json").write_text(json.dumps(released))
            cfg = build_model_config(
                "mini", parallelism=ParallelismConfig(), hf_assets_path=tmp
            )
            cp = ParallelismConfig(context_parallel_degree=2)
            with self.assertRaisesRegex(ValueError, "no CP"):
                build_model_config("mini", parallelism=cp, hf_assets_path=tmp)
            # Within original_max_position_embeddings the long factors are unused.
            build_model_config("mini", parallelism=cp, hf_assets_path=tmp, seq_len=64)
        attn = cfg.layers[0].attention
        self.assertEqual(attn.rope.dim, 96)
        self.assertEqual(attn.rope.original_seq_len, 4096)
        self.assertAlmostEqual(attn.rope.attention_scale, 1.1902380714238083)
        self.assertEqual(attn.qkv_linear.head_dim, 128)
        # The window exceeds the context, so it is dropped.
        self.assertNotIn("Sliding", type(attn.inner_attention).__qualname__)
        self.assertTrue(cfg.enable_weight_tying)

    def _check(self, hf, seq_len=SEQ):
        with tempfile.TemporaryDirectory() as tmp:
            hf.config.save_pretrained(tmp)
            cfg = build_model_config(
                "14B",
                parallelism=ParallelismConfig(),
                hf_assets_path=tmp,
                attn_backend="flex",
            )
        adapter = Phi4Model.state_dict_adapter_cls(cfg, None)
        model = cfg.build()
        model.init_states()
        converted = adapter.from_hf(dict(hf.state_dict()))
        missing, unexpected = model.load_state_dict(converted, strict=False)
        self.assertEqual(unexpected, [])
        self.assertEqual(
            [n for n in missing if n in dict(model.named_parameters())], []
        )
        self.assertEqual(
            sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in hf.parameters()),
        )

        # FlexAttention has no CPU backward, so gradients are compared on real
        # weights on GPU, not here.
        ids = torch.randint(0, VOCAB, (1, seq_len))
        positions = torch.arange(seq_len)
        with torch.no_grad():
            ref = hf.eval()(input_ids=ids, use_cache=False).logits[0]
            out = model.eval()(
                ids[0], positions, model._get_attention_metadata(positions)
            )
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

        back = adapter.to_hf(dict(model.state_dict()))
        self.assertEqual(set(back), set(hf.state_dict()))
        for name, value in hf.state_dict().items():
            torch.testing.assert_close(back[name], value, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
