# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Llama-architecture flavors: the adapter plus model reproduce HF logits for
both head layouts."""

import dataclasses
import unittest

import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.llama3.model import Llama3Model
from transformers import LlamaConfig, LlamaForCausalLM


class TestLlamaArchitectureFlavors(unittest.TestCase):
    def test_tiny_logits_match_hf(self):
        """Release theta, eps and head ratio on a tiny model, fp32."""
        from torchtitan.models.llama3.flavors import llama_arch

        # (kv heads of 32, theta, eps, head dim, tied)
        for kv, theta, eps, head_dim, tied in (
            (8, 500000, 1e-6, 16, False),  # llm-jp-4
            (32, 10000, 1e-5, 16, False),  # Sarashina2
            (32, 130000, 1e-5, 16, True),  # SmolLM2
            (8, 1000042, 1e-6, 32, False),  # Falcon3: head_dim > dim // heads
        ):
            with self.subTest(kv=kv, theta=theta):
                self._check(llama_arch, kv, theta, eps, head_dim, tied)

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
    from torchtitan.models.llama3.flavors import build_llama3_layers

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
        layers=build_llama3_layers(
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
