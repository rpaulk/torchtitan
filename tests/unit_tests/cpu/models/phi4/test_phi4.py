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

    def test_requires_hf_assets_path(self):
        with self.assertRaisesRegex(ValueError, "hf_assets_path"):
            build_model_config("14B", parallelism=ParallelismConfig())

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

    def _check(self, hf):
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
        self.assertEqual([n for n in missing if n in dict(model.named_parameters())], [])
        self.assertEqual(
            sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in hf.parameters()),
        )

        # FlexAttention has no CPU backward, so gradients are compared on real
        # weights on GPU, not here.
        ids = torch.randint(0, VOCAB, (1, SEQ))
        positions = torch.arange(SEQ)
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
