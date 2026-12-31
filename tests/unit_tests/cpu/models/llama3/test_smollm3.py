# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SmolLM3: tiny random HF model vs ours, and the adapter round trip."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.llama3.smollm3 import (
    build_model_config,
    make_model_config,
    SmolLM3Model,
)
from transformers import SmolLM3Config, SmolLM3ForCausalLM

SEQ, VOCAB, PAD = 40, 128, 5


def _tiny_hf(**kwargs) -> SmolLM3ForCausalLM:
    torch.manual_seed(0)
    hf = SmolLM3ForCausalLM(
        SmolLM3Config(
            vocab_size=VOCAB,
            hidden_size=64,
            intermediate_size=96,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=SEQ,
            pad_token_id=PAD,
            tie_word_embeddings=True,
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


class TestSmolLM3(unittest.TestCase):
    def test_config_is_read_from_config_json(self):
        released = dict(
            hidden_size=2048,
            intermediate_size=11008,
            num_hidden_layers=36,
            num_attention_heads=16,
            num_key_value_heads=4,
            no_rope_layer_interval=4,
            rope_theta=5000000.0,
            rope_scaling=None,
            rms_norm_eps=1e-6,
            initializer_range=0.02,
            max_position_embeddings=65536,
            pad_token_id=128004,
            tie_word_embeddings=True,
            use_sliding_window=False,
            sliding_window=None,
            vocab_size=128256,
        )
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "config.json").write_text(json.dumps(released))
            cfg = build_model_config(
                "3B", parallelism=ParallelismConfig(), hf_assets_path=tmp
            )
        self.assertEqual(len(cfg.layers), 36)
        self.assertEqual(
            [i for i, l in enumerate(cfg.layers) if l.attention.rope is None],
            list(range(3, 36, 4)),
        )
        self.assertEqual(cfg.layers[0].attention.rope.theta, 5000000.0)
        self.assertEqual(cfg.max_context_length, 65536)
        self.assertEqual(cfg.tok_embeddings.padding_idx, 128004)
        self.assertTrue(cfg.enable_weight_tying)

    def test_requires_hf_assets_path_and_known_flavor(self):
        with self.assertRaisesRegex(ValueError, "hf_assets_path"):
            build_model_config("3B", parallelism=ParallelismConfig())
        with self.assertRaisesRegex(ValueError, "Unknown SmolLM3 flavor"):
            build_model_config("9B", parallelism=ParallelismConfig())

    def test_rejects_unsupported_settings(self):
        base = _tiny_hf().config.to_dict()
        for name, extra in (
            ("attention_bias", dict(attention_bias=True)),
            ("layer_types", dict(layer_types=["chunked_attention"] * 8)),
        ):
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, name):
                    make_model_config(
                        {**base, **extra},
                        seq_len=SEQ,
                        parallelism=ParallelismConfig(),
                    )

    def test_logits_and_round_trip_match_hf(self):
        for name, extra in (
            ("released layout", {}),
            ("sliding window", dict(use_sliding_window=True, sliding_window=8)),
        ):
            with self.subTest(name):
                self._check(_tiny_hf(**extra))

    def _check(self, hf):
        with tempfile.TemporaryDirectory() as tmp:
            hf.config.save_pretrained(tmp)
            cfg = build_model_config(
                "3B",
                parallelism=ParallelismConfig(),
                hf_assets_path=tmp,
                attn_backend="flex",
            )
        adapter = SmolLM3Model.state_dict_adapter_cls(cfg, None)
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

        ids = torch.randint(0, VOCAB, (1, SEQ))
        positions = torch.arange(SEQ)
        with torch.no_grad():
            ref = hf.eval()(input_ids=ids, use_cache=False).logits[0]
            out = model.eval()(
                ids[0], positions, model._get_attention_metadata(positions)
            )
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

        back = adapter.to_hf(dict(model.state_dict()))
        # lm_head is tied to the embedding, so HF does not store it.
        for name, value in hf.state_dict().items():
            if name != "lm_head.weight":
                torch.testing.assert_close(back[name], value, rtol=0, atol=0)
        self.assertNotIn("lm_head.weight", back)


if __name__ == "__main__":
    unittest.main()
