# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The ``hf_config`` flavor (EuroLLM, Teuken, Salamandra, ALIA): tiny HF vs ours."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.llama3 import build_model_config
from torchtitan.models.llama3.model import Llama3Model
from transformers import LlamaConfig, LlamaForCausalLM

SEQ, VOCAB = 40, 128


def _tiny_hf(**kwargs) -> LlamaForCausalLM:
    torch.manual_seed(0)
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=VOCAB,
            hidden_size=64,
            intermediate_size=96,
            num_hidden_layers=3,
            num_attention_heads=4,
            head_dim=24,  # not hidden_size // heads
            max_position_embeddings=SEQ,
            attn_implementation="sdpa",
            **kwargs,
        )
    ).eval()


def _build(config: LlamaConfig):
    with tempfile.TemporaryDirectory() as tmp:
        config.save_pretrained(tmp)
        return build_model_config(
            "hf_config",
            parallelism=ParallelismConfig(),
            hf_assets_path=tmp,
            attn_backend="flex",
        )


class TestHfConfigFlavor(unittest.TestCase):
    def test_logits_and_round_trip_match_hf(self):
        cases = {
            # EuroLLM: a large theta, grouped queries.
            "plain": dict(
                num_key_value_heads=2,
                rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
                tie_word_embeddings=False,
            ),
            # Teuken: tied embeddings.
            "tied": dict(num_key_value_heads=2, tie_word_embeddings=True),
            # ALIA: llama3 RoPE scaling with its own context and factor.
            "llama3 rope": dict(
                num_key_value_heads=4,
                rope_parameters={
                    "rope_type": "llama3",
                    "rope_theta": 10000.0,
                    "factor": 40.0,
                    "low_freq_factor": 1.0,
                    "high_freq_factor": 4.0,
                    "original_max_position_embeddings": 16,
                },
            ),
        }
        for name, extra in cases.items():
            with self.subTest(name):
                self._check(_tiny_hf(**extra))

    def test_tied_weight_stored_only_as_lm_head(self):
        """Teuken base's layout: load it, and save under the same name."""
        hf = _tiny_hf(num_key_value_heads=2, tie_word_embeddings=True)
        state = dict(hf.state_dict())
        del state["model.embed_tokens.weight"]
        cfg = _build(hf.config)
        with tempfile.TemporaryDirectory() as tmp:
            index = {"weight_map": {k: "model-00001.safetensors" for k in state}}
            Path(tmp, "model.safetensors.index.json").write_text(json.dumps(index))
            adapter = Llama3Model.state_dict_adapter_cls(cfg, tmp)
        model = cfg.build()
        model.init_states()
        model.load_state_dict(adapter.from_hf(dict(state)), strict=False)
        torch.testing.assert_close(
            model.tok_embeddings.weight, state["lm_head.weight"], rtol=0, atol=0
        )
        self.assertEqual(set(adapter.to_hf(dict(model.state_dict()))), set(state))

    def test_unsupported_settings_are_rejected(self):
        with self.assertRaisesRegex(NotImplementedError, "attention_bias"):
            _build(_tiny_hf(attention_bias=True).config)

    def test_needs_config_json(self):
        with self.assertRaisesRegex(ValueError, "hf_assets_path"):
            build_model_config("hf_config", parallelism=ParallelismConfig())

    def _check(self, hf):
        cfg = _build(hf.config)
        adapter = Llama3Model.state_dict_adapter_cls(cfg, None)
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
        for key, value in expected.items():
            torch.testing.assert_close(back[key], value, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
