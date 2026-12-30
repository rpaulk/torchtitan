# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mistral 3: tiny random HF model vs ours, and the adapter round trip."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.mistral3 import build_model_config, Mistral3Model
from transformers import MistralConfig, MistralForCausalLM

SEQ, VOCAB = 40, 128
# head_dim differs from hidden_size // num_attention_heads, as in the 24B release.
TEXT_CONFIG = dict(
    vocab_size=VOCAB,
    hidden_size=80,
    intermediate_size=96,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    hidden_act="silu",
    rms_norm_eps=1e-5,
    rope_theta=1e9,
    max_position_embeddings=SEQ,
    initializer_range=0.02,
    sliding_window=None,
)


class TestMistral3(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        config = {"model_type": "mistral3", "text_config": TEXT_CONFIG}
        (self.path / "config.json").write_text(json.dumps(config))

        torch.manual_seed(0)
        self.hf = MistralForCausalLM(
            MistralConfig(
                **TEXT_CONFIG, tie_word_embeddings=False, attn_implementation="sdpa"
            )
        ).eval()
        # Ones-initialized norms would hide a weight mix-up.
        with torch.no_grad():
            for name, p in self.hf.named_parameters():
                if "norm" in name:
                    p.uniform_(0.5, 1.5)

    def _release_state(self):
        """The HF weights under the released checkpoint's names, plus vision."""
        state = {f"language_model.{k}": v for k, v in self.hf.state_dict().items()}
        vision = {
            "vision_tower.transformer.layers.0.attention.q_proj.weight": torch.ones(
                2, 2
            ),
            "multi_modal_projector.linear_2.weight": torch.ones(80, 2),
        }
        return state, vision

    def _config(self, backend="flex"):
        return build_model_config(
            "24B",
            parallelism=ParallelismConfig(),
            attn_backend=backend,
            hf_assets_path=str(self.path),
        )

    def test_config_is_read_from_checkpoint(self):
        cfg = self._config()
        attention = cfg.layers[0].attention
        self.assertEqual(len(cfg.layers), 3)
        self.assertEqual(attention.head_dim, 16)
        self.assertEqual(attention.rope.dim, 16)
        self.assertEqual(attention.rope.theta, 1e9)
        self.assertIsNone(attention.rope.scaling)
        self.assertEqual(attention.wo.in_features, 64)
        self.assertEqual(cfg.layers[0].attention_norm.eps, 1e-5)
        self.assertEqual(cfg.norm.eps, 1e-5)
        self.assertFalse(cfg.enable_weight_tying)
        with self.assertRaises(ValueError):
            build_model_config("24B", parallelism=ParallelismConfig())

    def test_apriel_llava_checkpoint_builds_as_15b(self):
        # Apriel 1.6's config.json: model_type "llava" around a Mistral text model.
        config = {"model_type": "llava", "text_config": TEXT_CONFIG}
        (self.path / "config.json").write_text(json.dumps(config))
        cfg = build_model_config(
            "15B", parallelism=ParallelismConfig(), hf_assets_path=str(self.path)
        )
        self.assertEqual(len(cfg.layers), 3)
        self.assertEqual(cfg.layers[0].attention.rope.theta, 1e9)

    def test_logits_and_round_trip_match_hf(self):
        state, vision = self._release_state()
        cfg = self._config()
        adapter = Mistral3Model.state_dict_adapter_cls(cfg, str(self.path))
        model = cfg.build()
        model.init_states()
        converted = adapter.from_hf({**state, **vision})
        self.assertEqual(set(converted), set(dict(model.named_parameters())))
        missing, unexpected = model.load_state_dict(converted, strict=False)
        self.assertEqual(unexpected, [])
        self.assertEqual(
            [n for n in missing if n in dict(model.named_parameters())], []
        )
        model.eval()

        ids = torch.randint(0, VOCAB, (1, SEQ))
        positions = torch.arange(SEQ)
        with torch.no_grad():
            ref = self.hf(input_ids=ids, use_cache=False).logits[0]
            out = model(ids[0], positions, model._get_attention_metadata(positions))
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

        back = adapter.to_hf(dict(model.state_dict()))
        self.assertEqual(set(back), set(state))
        for name, value in state.items():
            torch.testing.assert_close(back[name], value, rtol=0, atol=0)

    def test_transformers_multimodal_names(self):
        state, _ = self._release_state()
        adapter = Mistral3Model.state_dict_adapter_cls(self._config(), None)
        expected = adapter.from_hf(state)
        in_memory = {
            k.replace("language_model.model.", "model.language_model.").replace(
                "language_model.lm_head.", "lm_head."
            ): v
            for k, v in state.items()
        }
        in_memory["model.vision_tower.ln_pre.weight"] = torch.ones(2)
        in_memory["model.multi_modal_projector.norm.weight"] = torch.ones(2)
        out = adapter.from_hf(in_memory)
        self.assertEqual(set(out), set(expected))
        for name, value in expected.items():
            torch.testing.assert_close(out[name], value, rtol=0, atol=0)

    def test_export_copies_vision_weights(self):
        state, vision = self._release_state()
        state = {k: v.contiguous().clone() for k, v in state.items()}
        save_file({**state, **vision}, self.path / "model-00001-of-00001.safetensors")
        index = {"weight_map": {k: "model-00001-of-00001.safetensors" for k in state}}
        (self.path / "model.safetensors.index.json").write_text(json.dumps(index))
        adapter = Mistral3Model.state_dict_adapter_cls(self._config(), str(self.path))

        out = adapter.to_hf_export(adapter.from_hf(state))

        self.assertEqual(set(out), set(state) | set(vision))
        self.assertLessEqual(set(out), set(adapter.fqn_to_index_mapping))
        for name, value in {**state, **vision}.items():
            torch.testing.assert_close(out[name], value, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
