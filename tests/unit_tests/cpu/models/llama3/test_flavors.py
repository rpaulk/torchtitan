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
# (kv heads, vocab, ffn, theta, eps, max context)
RELEASES = {
    "llm-jp-4-8B": (8, 196608, 14336, 500000, 1e-6, 65536),
    "sarashina2-7B": (32, 102400, 11008, 10000, 1e-5, 4096),
}


class TestLlamaArchitectureFlavors(unittest.TestCase):
    def test_fields_match_release_config(self):
        for flavor, (kv, vocab, ffn, theta, eps, ctx) in RELEASES.items():
            with self.subTest(flavor=flavor):
                cfg = build_model_config(flavor, parallelism=ParallelismConfig())
                layer = cfg.layers[0]
                self.assertEqual(cfg.dim, 4096)
                self.assertEqual(len(cfg.layers), 32)
                self.assertEqual(cfg.vocab_size, vocab)
                self.assertEqual(cfg.max_context_length, ctx)
                self.assertFalse(cfg.enable_weight_tying)
                self.assertEqual(layer.attention.qkv_linear.n_heads, 32)
                self.assertEqual(layer.attention.qkv_linear.n_kv_heads, kv)
                self.assertEqual(layer.feed_forward.w13.out_features, ffn)
                self.assertEqual(layer.attention.rope.theta, theta)
                self.assertIsNone(layer.attention.rope.scaling)
                self.assertEqual(cfg.norm.eps, eps)
                self.assertEqual(layer.attention_norm.eps, eps)
                self.assertEqual(layer.ffn_norm.eps, eps)

    def test_tiny_logits_match_hf(self):
        """Release theta, eps and head ratio on a tiny model, fp32."""
        from torchtitan.models.llama3.flavors import _untied_8b_class

        # (kv heads of 32, theta, eps)
        for kv, theta, eps in ((8, 500000, 1e-6), (32, 10000, 1e-5)):
            with self.subTest(kv=kv):
                self._check(_untied_8b_class, kv, theta, eps)

    def _check(self, builder, kv, theta, eps):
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
                rope_theta=theta,
                rms_norm_eps=eps,
                max_position_embeddings=seq,
                tie_word_embeddings=False,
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
        )
        cfg = _shrink(cfg, dim=64, n_heads=4, n_kv_heads=kv // 8, n_layers=2)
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
        for name, value in hf.state_dict().items():
            torch.testing.assert_close(back[name], value, rtol=0, atol=0)


def _shrink(cfg, *, dim, n_heads, n_kv_heads, n_layers):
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
            hidden_dim=layer.feed_forward.w13.out_features,
            norm_eps=layer.attention_norm.eps,
            rope=dataclasses.replace(layer.attention.rope, dim=dim // n_heads),
            attn_backend="flex",
            enable_sp=False,
        ),
    )


if __name__ == "__main__":
    unittest.main()
