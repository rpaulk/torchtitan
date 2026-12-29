# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Llama-architecture flavors: fields match the released configs, and the
adapter plus model reproduce HF logits for both head layouts."""

import dataclasses
import unittest

import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.llama3 import build_model_config
from torchtitan.models.llama3.model import Llama3Model
from transformers import LlamaConfig, LlamaForCausalLM

# Values from each release's config.json:
# (dim, layers, heads, kv heads, head dim, vocab, ffn, theta, eps, max context, tied)
RELEASES = {
    "llm-jp-4-8B": (4096, 32, 32, 8, 128, 196608, 14336, 500000, 1e-6, 65536, False),
    "sarashina2-7B": (4096, 32, 32, 32, 128, 102400, 11008, 10000, 1e-5, 4096, False),
    "sarashina2-70B": (8192, 80, 64, 8, 128, 102400, 28672, 10000, 1e-5, 8192, False),
    "swallow-70B-instruct": (
        (8192, 80, 64, 8, 128, 128256, 28672, 500000, 1e-5, 131072, False)
    ),
    "smollm2-1.7B": (2048, 24, 32, 32, 64, 49152, 8192, 130000, 1e-5, 8192, True),
    "falcon3-10B": (3072, 40, 12, 4, 256, 131072, 23040, 1000042, 1e-6, 32768, False),
}


class TestLlamaArchitectureFlavors(unittest.TestCase):
    def test_fields_match_release_config(self):
        for flavor, release in RELEASES.items():
            dim, n_layers, heads, kv, head_dim, vocab, ffn = release[:7]
            theta, eps, ctx, tied = release[7:]
            with self.subTest(flavor=flavor):
                cfg = build_model_config(flavor, parallelism=ParallelismConfig())
                layer = cfg.layers[0]
                self.assertEqual(cfg.dim, dim)
                self.assertEqual(len(cfg.layers), n_layers)
                self.assertEqual(cfg.vocab_size, vocab)
                self.assertEqual(cfg.max_context_length, ctx)
                self.assertEqual(cfg.enable_weight_tying, tied)
                self.assertEqual(layer.attention.qkv_linear.n_heads, heads)
                self.assertEqual(layer.attention.qkv_linear.n_kv_heads, kv)
                self.assertEqual(layer.attention.qkv_linear.head_dim, head_dim)
                self.assertEqual(layer.feed_forward.w13.out_features, ffn)
                self.assertEqual(layer.attention.rope.dim, head_dim)
                self.assertEqual(layer.attention.rope.theta, theta)
                self.assertIsNone(layer.attention.rope.scaling)
                self.assertEqual(cfg.norm.eps, eps)
                self.assertEqual(layer.attention_norm.eps, eps)
                self.assertEqual(layer.ffn_norm.eps, eps)

    def test_70b_matches_llama33_release_config(self):
        """Also Llama-3.3-Swallow-70B base, which releases the same settings."""
        cfg = build_model_config("70B", parallelism=ParallelismConfig())
        attn = cfg.layers[0].attention
        self.assertEqual((cfg.dim, len(cfg.layers), cfg.vocab_size), (8192, 80, 128256))
        self.assertEqual(
            (attn.qkv_linear.n_heads, attn.qkv_linear.n_kv_heads), (64, 8)
        )
        self.assertEqual(cfg.layers[0].feed_forward.w13.out_features, 28672)
        self.assertFalse(cfg.enable_weight_tying)
        self.assertEqual(attn.rope.theta, 500000)
        scaling = attn.rope.scaling
        self.assertEqual(
            (
                scaling.factor,
                scaling.low_freq_factor,
                scaling.high_freq_factor,
                scaling.original_max_position_embeddings,
            ),
            (8.0, 1.0, 4.0, 8192),
        )

    def test_tiny_logits_match_hf(self):
        """Release theta, eps and head ratio on a tiny model, fp32."""
        from torchtitan.models.llama3.flavors import _llama_arch

        # (kv heads of 32, theta, eps, head dim, tied)
        for kv, theta, eps, head_dim, tied in (
            (8, 500000, 1e-6, 16, False),  # llm-jp-4
            (32, 10000, 1e-5, 16, False),  # Sarashina2
            (32, 130000, 1e-5, 16, True),  # SmolLM2
            (8, 1000042, 1e-6, 32, False),  # Falcon3: head_dim > dim // heads
        ):
            with self.subTest(kv=kv, theta=theta):
                self._check(_llama_arch, kv, theta, eps, head_dim, tied)

    def _check(self, builder, kv, theta, eps, head_dim, tied):
        torch.manual_seed(0)
        vocab, ffn, seq = 128, 96, 24
        hf = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=vocab,
                hidden_size=64,
                intermediate_size=ffn,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=kv // 8,
                head_dim=head_dim,
                rope_theta=theta,
                rms_norm_eps=eps,
                max_position_embeddings=seq,
                tie_word_embeddings=tied,
                attn_implementation="sdpa",
            )
        ).eval()

        cfg = builder(
            "flex",
            seq_len=seq,
            parallelism=ParallelismConfig(),
            n_kv_heads=kv // 8,
            vocab_size=vocab,
            hidden_dim=ffn,
            theta=theta,
            norm_eps=eps,
            tie_weights=tied,
        )
        cfg = _shrink(
            cfg, dim=64, n_heads=4, n_kv_heads=kv // 8, n_layers=2, head_dim=head_dim
        )
        adapter = Llama3Model.state_dict_adapter_cls(cfg, None)
        model = cfg.build()
        model.init_states()
        model.load_state_dict(adapter.from_hf(dict(hf.state_dict())), strict=False)
        model.eval()

        ids = torch.randint(0, vocab, (1, seq))
        with torch.no_grad():
            ref = hf(input_ids=ids, use_cache=False).logits[0]
            positions = torch.arange(seq)
            out = model(ids[0], positions, model._get_attention_metadata(positions))
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

        back = adapter.to_hf(dict(model.state_dict()))
        expected = dict(hf.state_dict())
        if tied:
            del expected["lm_head.weight"]  # exported once, as the embeddings
        self.assertEqual(set(back), set(expected))
        for name, value in expected.items():
            torch.testing.assert_close(back[name], value, rtol=0, atol=0)


def _shrink(cfg, *, dim, n_heads, n_kv_heads, n_layers, head_dim):
    """Rebuild the flavor's layers at a tiny size, keeping theta and eps."""
    from torchtitan.models.llama3.flavors import _build_llama3_layers

    layer = cfg.layers[0]
    vocab = cfg.vocab_size
    return dataclasses.replace(
        cfg,
        dim=dim,
        tok_embeddings=dataclasses.replace(
            cfg.tok_embeddings, num_embeddings=vocab, embedding_dim=dim
        ),
        norm=dataclasses.replace(cfg.norm, normalized_shape=dim),
        lm_head=dataclasses.replace(cfg.lm_head, in_features=dim),
        layers=_build_llama3_layers(
            n_layers=n_layers,
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            hidden_dim=layer.feed_forward.w13.out_features,
            norm_eps=layer.attention_norm.eps,
            rope=dataclasses.replace(layer.attention.rope, dim=head_dim),
            attn_backend="flex",
            enable_sp=False,
        ),
    )


if __name__ == "__main__":
    unittest.main()
