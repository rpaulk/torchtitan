# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""OLMo 3: tiny random HF model vs ours, and the adapter round trip."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.olmo3 import build_model_config, Olmo3Model
from torchtitan.models.olmo3.flavors import make_model_config
from transformers import Olmo3Config, Olmo3ForCausalLM

SEQ, VOCAB, WINDOW, ORIGINAL = 40, 128, 8, 16
# Copies of the released config.json files.
CONFIGS = Path(__file__).parent / "configs"
DIRS = {"7B": "Olmo-3-1025-7B", "32B": "Olmo-3-1125-32B"}


def _build(hf: dict, flavor: str = "7B", **kwargs):
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "config.json").write_text(json.dumps(hf))
        return build_model_config(
            flavor, parallelism=ParallelismConfig(), hf_assets_path=tmp, **kwargs
        )


def _released(flavor: str = "7B") -> dict:
    return json.loads((CONFIGS / DIRS[flavor] / "config.json").read_text())


class TestOlmo3(unittest.TestCase):
    def test_flavor_layer_pattern_and_sizes(self):
        for flavor, layers, kv, ffn in (("7B", 32, 32, 11008), ("32B", 64, 8, 27648)):
            with self.subTest(flavor=flavor):
                cfg = build_model_config(
                    flavor,
                    parallelism=ParallelismConfig(),
                    hf_assets_path=str(CONFIGS / DIRS[flavor]),
                )
                self.assertEqual(cfg.max_context_length, 65536)
                self.assertEqual(cfg.tok_embeddings.padding_idx, 100277)
                self.assertEqual(len(cfg.layers), layers)
                self.assertEqual(cfg.layers[0].attention.n_kv_heads, kv)
                self.assertEqual(cfg.layers[0].feed_forward.w13.out_features, ffn)
                full = [
                    i
                    for i, layer in enumerate(cfg.layers)
                    if layer.attention.rope.scaling is not None
                ]
                self.assertEqual(full, list(range(3, layers, 4)))

    def test_settings_follow_config_json(self):
        hf = _released()
        hf.update(
            num_hidden_layers=2,
            layer_types=["full_attention", "sliding_attention"],
            sliding_window=17,
            intermediate_size=64,
            rms_norm_eps=1e-3,
            pad_token_id=5,
            max_position_embeddings=512,
            rope_theta=1234,
        )
        hf["rope_scaling"].update(factor=4.0, beta_fast=16.0, beta_slow=2.0)
        del hf["rope_scaling"]["attention_factor"]
        cfg = _build(hf)
        full, sliding = (layer.attention for layer in cfg.layers)
        scaling = full.rope.scaling
        self.assertEqual(
            (
                scaling.factor,
                scaling.beta_fast,
                scaling.beta_slow,
                scaling.original_seq_len,
            ),
            (4.0, 16.0, 2.0, 8192),
        )
        self.assertIsNone(sliding.rope.scaling)
        self.assertEqual(sliding.inner_attention.sliding_window_size, 17)
        self.assertEqual((full.rope.theta, sliding.rope.theta), (1234, 1234))
        self.assertEqual(cfg.norm.eps, 1e-3)
        self.assertEqual(cfg.tok_embeddings.padding_idx, 5)
        self.assertEqual(cfg.max_context_length, 512)
        with self.assertRaisesRegex(ValueError, "exceeds max context"):
            _build(hf, seq_len=513)

    def test_transformers5_rope_parameters(self):
        released = _released()
        saved = Olmo3Config.from_dict(dict(released)).to_dict()
        self.assertIn("rope_parameters", saved)
        for a, b in zip(_build(released).layers, _build(saved).layers, strict=True):
            self.assertEqual(a.attention.rope, b.attention.rope)

    def test_unsupported_settings_raise(self):
        with self.assertRaisesRegex(ValueError, "hf_assets_path"):
            build_model_config("7B", parallelism=ParallelismConfig())
        hf = _released()
        hf["rope_scaling"]["attention_factor"] = 1.0
        with self.assertRaisesRegex(ValueError, "attention_factor"):
            _build(hf)

    def test_tensor_parallel_rejected(self):
        with self.assertRaisesRegex(ValueError, "tensor parallelism"):
            build_model_config(
                "7B", parallelism=ParallelismConfig(tensor_parallel_degree=2)
            )

    def test_parallelize_rejects_tensor_parallel(self):
        """Parallelism overridden after the config was built is still rejected."""
        with torch.device("meta"):
            model = _build(_released(), seq_len=16).build()
        with self.assertRaisesRegex(ValueError, "tensor parallelism"):
            model.parallelize(
                parallelism_context=None,
                precision=PrecisionConfig(),
                parallelism=ParallelismConfig(tensor_parallel_degree=2),
                local_compile=LocalCompileConfig(),
                activation_remat=None,
                dump_folder="",
            )

    def test_logits_and_round_trip_match_hf(self):
        # kv == heads is the 7B layout; fewer kv heads is the 32B layout.
        for kv in (4, 2):
            with self.subTest(kv=kv):
                self._check(kv)

    def _check(self, kv):
        torch.manual_seed(0)
        types = ["sliding_attention"] * 3 + ["full_attention"]
        hf = Olmo3ForCausalLM(
            Olmo3Config(
                vocab_size=VOCAB,
                hidden_size=64,
                intermediate_size=96,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=kv,
                rms_norm_eps=1e-6,
                max_position_embeddings=SEQ,
                sliding_window=WINDOW,
                layer_types=types,
                rope_parameters={
                    "sliding_attention": {"rope_type": "default", "rope_theta": 500000},
                    "full_attention": {
                        "rope_type": "yarn",
                        "rope_theta": 500000,
                        "factor": 8.0,
                        "beta_fast": 32.0,
                        "beta_slow": 1.0,
                        "original_max_position_embeddings": ORIGINAL,
                    },
                },
                tie_word_embeddings=False,
                attn_implementation="sdpa",
            )
        ).eval()
        # Ones-initialized norms would hide a permutation mistake.
        with torch.no_grad():
            for name, p in hf.named_parameters():
                if "norm" in name:
                    p.uniform_(0.5, 1.5)

        cfg = make_model_config(
            "flex",
            seq_len=SEQ,
            parallelism=ParallelismConfig(),
            dim=64,
            n_layers=4,
            n_heads=4,
            n_kv_heads=kv,
            hidden_dim=96,
            vocab_size=VOCAB,
            sliding_window=WINDOW,
            yarn_original_seq_len=ORIGINAL,
        )
        adapter = Olmo3Model.state_dict_adapter_cls(cfg, None)
        model = cfg.build()
        model.init_states()
        converted = adapter.from_hf(dict(hf.state_dict()))
        missing, unexpected = model.load_state_dict(converted, strict=False)
        self.assertEqual(unexpected, [])
        self.assertEqual(
            [n for n in missing if n in dict(model.named_parameters())], []
        )
        model.eval()

        ids = torch.randint(0, VOCAB, (1, SEQ))
        positions = torch.arange(SEQ)
        with torch.no_grad():
            ref = hf(input_ids=ids, use_cache=False).logits[0]
            out = model(ids[0], positions, model._get_attention_metadata(positions))
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

        back = adapter.to_hf(dict(model.state_dict()))
        for name, value in hf.state_dict().items():
            torch.testing.assert_close(back[name], value, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
