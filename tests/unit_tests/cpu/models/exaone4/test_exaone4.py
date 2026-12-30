# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EXAONE 4: tiny random HF model vs ours, and the adapter round trip."""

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
from torchtitan.models.exaone4 import build_model_config, Exaone4Model
from transformers import Exaone4Config, Exaone4ForCausalLM
from transformers.models.exaone4.modeling_exaone4 import Exaone4RotaryEmbedding

# Copies of the released config.json files.
CONFIGS = Path(__file__).parent / "configs"

SEQ, VOCAB = 40, 128


def _check(test, hf, flavor, build_model_config):
    with tempfile.TemporaryDirectory() as tmp:
        hf.config.save_pretrained(tmp)
        cfg = build_model_config(
            flavor, parallelism=ParallelismConfig(), hf_assets_path=tmp
        )
    adapter = Exaone4Model.state_dict_adapter_cls(cfg, None)
    model = cfg.build()
    model.init_states()
    converted = adapter.from_hf(dict(hf.state_dict()))
    missing, unexpected = model.load_state_dict(converted, strict=False)
    test.assertEqual(unexpected, [])
    test.assertEqual([n for n in missing if n in dict(model.named_parameters())], [])
    test.assertEqual(
        sum(p.numel() for p in model.parameters()),
        sum(p.numel() for p in hf.parameters()),
    )

    # FlexAttention has no CPU backward; gradients are compared on real weights.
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
    test.assertEqual(sorted(back), sorted(expected))
    for name, value in expected.items():
        torch.testing.assert_close(back[name], value, rtol=0, atol=0)


def _randomize_norms(hf):
    # Ones-initialized norms would hide a mapping mistake.
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
    return hf.float().eval()


def _released(name):
    return json.loads((CONFIGS / name / "config.json").read_text())


def _tiny_hf(**kwargs):
    torch.manual_seed(0)
    settings = dict(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=SEQ,
        pad_token_id=0,
        rope_parameters={
            "rope_type": "llama3",
            "rope_theta": 1000000.0,
            "factor": 16.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8,
        },
        sliding_window=None,
        layer_types=["full_attention"] * 4,
        attn_implementation="sdpa",
        dtype=torch.float32,
    )
    settings.update(kwargs)
    return _randomize_norms(Exaone4ForCausalLM(Exaone4Config(**settings)))


def _build(flavor, **kwargs):
    return build_model_config(
        flavor,
        parallelism=ParallelismConfig(),
        hf_assets_path=str(CONFIGS / f"EXAONE-{flavor}"),
        **kwargs,
    )


class TestExaone4(unittest.TestCase):
    def test_released_1_2b(self):
        cfg = _build("4.0-1.2B")
        self.assertEqual(len(cfg.layers), 30)
        self.assertTrue(cfg.enable_weight_tying)
        self.assertFalse(cfg.multimodal)
        with torch.device("meta"):
            ours = cfg.build()
            hf = Exaone4ForCausalLM(
                Exaone4Config.from_dict(_released("EXAONE-4.0-1.2B"))
            )
        self.assertEqual(
            sum(p.numel() for p in ours.parameters()),
            sum(p.numel() for p in hf.parameters()),
        )

    def test_released_33b_text_decoder(self):
        cfg = _build("4.5-33B")
        self.assertTrue(cfg.multimodal)
        self.assertEqual(len(cfg.layers), 64)
        # Three sliding layers with RoPE, then one full layer without.
        ropes = [layer.attention.rope is not None for layer in cfg.layers]
        self.assertEqual(ropes, [True, True, True, False] * 16)
        attn = cfg.layers[0].attention
        self.assertEqual((attn.n_heads, attn.n_kv_heads, attn.head_dim), (40, 8, 128))
        self.assertEqual(attn.inner_attention.sliding_window_size, 4096)
        hf = Exaone4Config.from_dict(_released("EXAONE-4.5-33B")["text_config"])
        with torch.device("meta"):
            ours = cfg.build()
            ref = Exaone4ForCausalLM(hf)
        self.assertEqual(
            sum(p.numel() for p in ours.parameters()),
            sum(p.numel() for p in ref.parameters()),
        )

    def test_released_rope_is_bitwise_hf(self):
        ref = Exaone4RotaryEmbedding(
            Exaone4Config.from_dict(_released("EXAONE-4.0-1.2B"))
        )
        rope = _build("4.0-1.2B", seq_len=8192).layers[0].attention.rope
        torch.testing.assert_close(rope.inv_freq(), ref.inv_freq, rtol=0, atol=0)
        positions = torch.arange(8192)
        for dtype in (torch.float32, torch.bfloat16):
            cos, sin = ref(torch.empty(1, dtype=dtype), positions[None])
            cache = rope.build().cache.to(dtype)
            torch.testing.assert_close(cache[:, :64], cos[0], rtol=0, atol=0)
            torch.testing.assert_close(cache[:, 64:], sin[0], rtol=0, atol=0)

    def test_logits_and_round_trip_match_hf(self):
        for name, extra in (
            ("full attention", {}),
            ("tied", dict(tie_word_embeddings=True)),
            (
                "sliding LLLG",
                dict(
                    sliding_window=5,
                    layer_types=["sliding_attention"] * 3 + ["full_attention"],
                ),
            ),
        ):
            with self.subTest(name):
                _check(self, _tiny_hf(**extra), "4.0-1.2B", build_model_config)

    def test_multimodal_names(self):
        cfg = _build("4.5-33B", seq_len=16)
        adapter = Exaone4Model.state_dict_adapter_cls(cfg, None)
        hf = {
            "model.language_model.embed_tokens.weight": torch.zeros(2, 2),
            "model.language_model.norm.weight": torch.zeros(2),
            "model.visual.patch_embed.proj.weight": torch.zeros(2),
            "mtp.fc.weight": torch.zeros(2),
            "lm_head.weight": torch.ones(2, 2),
        }
        ours = adapter.from_hf(hf)
        self.assertEqual(
            sorted(ours), ["lm_head.weight", "norm.weight", "tok_embeddings.weight"]
        )
        self.assertEqual(
            sorted(adapter.to_hf(ours)),
            sorted(k for k in hf if not k.startswith(("model.visual.", "mtp."))),
        )

    def test_every_state_is_placed_under_multiple_ranks(self):
        """FSDP distributes each parameter; an undeclared one fails at startup."""
        cfg = _build("4.5-33B", seq_len=16)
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
