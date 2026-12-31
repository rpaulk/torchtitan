# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Dense Nemotron (llama3/nemotron.py): tiny random HF model vs ours, and the adapter round trip."""

import tempfile
import unittest

import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.llama3.nemotron import build_model_config, NemotronModel
from transformers import NemotronConfig, NemotronForCausalLM

SEQ, VOCAB = 40, 128


def _tiny_hf(*, tied: bool) -> NemotronForCausalLM:
    torch.manual_seed(0)
    hf = NemotronForCausalLM(
        NemotronConfig(
            vocab_size=VOCAB,
            hidden_size=64,
            intermediate_size=96,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=24,  # not hidden_size // heads, as Luciole 23B
            max_position_embeddings=SEQ,
            tie_word_embeddings=tied,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 2000000.0,
                "partial_rotary_factor": 0.5,
            },
            attn_implementation="sdpa",
        )
    ).eval()
    # Untrained norms would hide a mapping or a 1 + weight mistake.
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "norm" in name:
                p.uniform_(-0.5, 0.5)
    return hf


class TestNemotron(unittest.TestCase):
    def test_logits_and_round_trip_match_hf(self):
        for tied in (False, True):
            with self.subTest(tied=tied):
                self._check(_tiny_hf(tied=tied))

    def test_released_flavor_needs_config_json(self):
        with self.assertRaisesRegex(ValueError, "hf_assets_path"):
            build_model_config("23B", parallelism=ParallelismConfig())

    def test_tensor_parallel_is_rejected(self):
        with self.assertRaisesRegex(NotImplementedError, "tensor"):
            build_model_config(
                "1B",
                parallelism=ParallelismConfig(tensor_parallel_degree=2),
            )

    def _check(self, hf):
        with tempfile.TemporaryDirectory() as tmp:
            hf.config.save_pretrained(tmp)
            cfg = build_model_config(
                "1B",
                parallelism=ParallelismConfig(),
                hf_assets_path=tmp,
                attn_backend="flex",
            )
        adapter = NemotronModel.state_dict_adapter_cls(cfg, None)
        model = cfg.build()
        model.init_states()
        converted = adapter.from_hf(dict(hf.state_dict()))
        missing, unexpected = model.load_state_dict(converted, strict=False)
        if cfg.enable_weight_tying:
            unexpected = [k for k in unexpected if k != "lm_head.weight"]
        self.assertEqual(unexpected, [])
        self.assertEqual(
            [n for n in missing if n in dict(model.named_parameters())], []
        )
        self.assertEqual(
            sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in hf.parameters()),
        )

        ids = torch.randint(0, VOCAB, (SEQ,))
        positions = torch.arange(SEQ)
        with torch.no_grad():
            ref = hf(input_ids=ids[None], use_cache=False).logits[0]
            out = model.eval()(
                ids, positions, model._get_attention_metadata(positions)
            )
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

        back = adapter.to_hf(dict(model.state_dict()))
        expected = hf.state_dict()
        if cfg.enable_weight_tying:
            expected.pop("lm_head.weight")
        self.assertEqual(set(back), set(expected))
        for name, value in expected.items():
            torch.testing.assert_close(back[name], value, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
