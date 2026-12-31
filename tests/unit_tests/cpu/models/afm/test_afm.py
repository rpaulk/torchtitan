# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""AFM: tiny random HF model vs ours, and the adapter round trip."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.afm import AFMModel, build_model_config
from transformers import ArceeConfig, ArceeForCausalLM
from transformers.models.arcee.modeling_arcee import ArceeRotaryEmbedding

# Copy of the released config.json.
CONFIG_DIR = Path(__file__).parent / "configs" / "AFM-4.5B-Base"

SEQ, VOCAB = 40, 128


def _released() -> dict:
    return json.loads((CONFIG_DIR / "config.json").read_text())


def _build(hf: dict, **kwargs):
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "config.json").write_text(json.dumps(hf))
        return build_model_config(
            "4.5B", parallelism=ParallelismConfig(), hf_assets_path=tmp, **kwargs
        )


def _tiny_hf(**kwargs) -> ArceeForCausalLM:
    torch.manual_seed(0)
    settings = dict(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=SEQ,
        # Positions beyond the pretraining length, so YaRN changes the output.
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 10000.0,
            "factor": 20.0,
            "original_max_position_embeddings": 16,
            "beta_fast": 4.0,
            "beta_slow": 1.0,
        },
        attn_implementation="sdpa",
        dtype=torch.float32,
    )
    settings.update(kwargs)
    hf = ArceeForCausalLM(ArceeConfig(**settings)).float().eval()
    # Ones-initialized norms would hide a mapping mistake.
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
    return hf


class TestAFM(unittest.TestCase):
    def test_released_flavor(self):
        cfg = build_model_config(
            "4.5B", parallelism=ParallelismConfig(), hf_assets_path=str(CONFIG_DIR)
        )
        self.assertEqual(len(cfg.layers), 36)
        attn = cfg.layers[0].attention
        self.assertEqual((attn.n_heads, attn.n_kv_heads, attn.head_dim), (20, 4, 128))
        self.assertEqual(cfg.layers[0].feed_forward.w1.out_features, 18432)
        self.assertEqual((cfg.dim, cfg.vocab_size), (2560, 128004))
        self.assertEqual(cfg.max_context_length, 65536)
        self.assertFalse(cfg.enable_weight_tying)
        rope = attn.rope
        self.assertEqual((rope.yarn_factor, rope.theta), (20.0, 10000.0))
        self.assertEqual(rope.original_max_position_embeddings, 4096)

        with torch.device("meta"):
            ours = cfg.build()
            hf = ArceeForCausalLM(ArceeConfig.from_dict(_released()))
        self.assertEqual(
            sum(p.numel() for p in ours.parameters()),
            sum(p.numel() for p in hf.parameters()),
        )

    def test_released_rope_is_bitwise_hf(self):
        hf = ArceeRotaryEmbedding(ArceeConfig.from_dict(_released()))
        rope = _build(_released(), seq_len=8192).layers[0].attention.rope
        torch.testing.assert_close(rope.inv_freq(), hf.inv_freq, rtol=0, atol=0)
        self.assertEqual(rope.yarn_attention_factor, hf.attention_scaling)

        positions = torch.arange(8192)
        for dtype in (torch.float32, torch.bfloat16):
            cos, sin = hf(torch.empty(1, dtype=dtype), positions[None])
            cache = rope.build().cache.to(dtype)
            torch.testing.assert_close(cache[:, :128], cos[0], rtol=0, atol=0)
            torch.testing.assert_close(cache[:, 128:], sin[0], rtol=0, atol=0)

    def test_settings_follow_config_json(self):
        hf = _released()
        hf.update(
            num_hidden_layers=2,
            intermediate_size=64,
            rms_norm_eps=1e-3,
            max_position_embeddings=512,
            rope_theta=1234,
        )
        hf["rope_scaling"].update(
            factor=4.0, beta_fast=8.0, original_max_position_embeddings=128
        )
        cfg = _build(hf)
        self.assertEqual(len(cfg.layers), 2)
        rope = cfg.layers[0].attention.rope
        self.assertEqual(
            (rope.theta, rope.yarn_factor, rope.beta_fast), (1234, 4.0, 8.0)
        )
        self.assertEqual(rope.original_max_position_embeddings, 128)
        self.assertEqual(cfg.norm.eps, 1e-3)
        self.assertEqual(cfg.max_context_length, 512)
        with self.assertRaisesRegex(ValueError, "exceeds max context"):
            _build(hf, seq_len=513)
        with self.assertRaisesRegex(NotImplementedError, "mlp_bias"):
            _build(hf | {"mlp_bias": True})

    def test_transformers5_rope_parameters(self):
        released = _released()
        saved = ArceeConfig.from_dict(dict(released)).to_dict()
        self.assertIn("rope_parameters", saved)
        self.assertEqual(
            _build(released).layers[0].attention.rope,
            _build(saved).layers[0].attention.rope,
        )

    def test_missing_hf_assets_path_or_unknown_flavor(self):
        with self.assertRaisesRegex(ValueError, "hf_assets_path"):
            build_model_config("4.5B", parallelism=ParallelismConfig())
        with self.assertRaisesRegex(ValueError, "Unknown AFM flavor"):
            build_model_config("9B", parallelism=ParallelismConfig())

    def test_logits_and_round_trip_match_hf(self):
        for name, extra in (
            ("yarn", {}),
            (
                "default rope, tied",
                dict(
                    rope_parameters={"rope_type": "default", "rope_theta": 500.0},
                    tie_word_embeddings=True,
                ),
            ),
        ):
            with self.subTest(name):
                self._check(_tiny_hf(**extra))

    def _check(self, hf):
        with tempfile.TemporaryDirectory() as tmp:
            hf.config.save_pretrained(tmp)
            cfg = build_model_config(
                "4.5B", parallelism=ParallelismConfig(), hf_assets_path=tmp
            )
        adapter = AFMModel.state_dict_adapter_cls(cfg, None)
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
            ref = hf(input_ids=ids, use_cache=False).logits[0]
            out = model.eval()(
                ids[0], positions, model._get_attention_metadata(positions)
            )
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

        back = adapter.to_hf(dict(model.state_dict()))
        expected = dict(hf.state_dict())
        if hf.config.tie_word_embeddings:
            del expected["lm_head.weight"]
        self.assertEqual(sorted(back), sorted(expected))
        for name, value in expected.items():
            torch.testing.assert_close(back[name], value, rtol=0, atol=0)

    def test_every_state_is_placed_under_multiple_ranks(self):
        """FSDP distributes each parameter; an undeclared one fails at startup."""
        cfg = _build(_released() | {"num_hidden_layers": 2}, seq_len=16)
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
        self.addCleanup(dist.destroy_process_group)
        context = ParallelismContext(
            dp_replicate=1, dp_shard=4, cp=1, tp=1, pp=1, ep=1, world_size=4,
            enable_sequence_parallel=False,
        )
        with mock.patch("torchtitan.distributed.parallelism_context.device_type", "cpu"):
            context.build_mesh()
        with context.activate_spmd(), torch.device("meta"):
            model = cfg.build()
            model._parallelize(context)
        undeclared = []
        for module_name, module in model.named_modules():
            config = getattr(module, "_sharding_config", None)
            declared = {} if config is None else config.state_shardings or {}
            undeclared += [
                f"{module_name}.{name}"
                for name, _ in module.named_parameters(recurse=False)
                if name not in declared
            ]
        self.assertEqual(undeclared, [])


if __name__ == "__main__":
    unittest.main()
