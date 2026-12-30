# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HyperCLOVAX: tiny random HF model vs ours, and the adapter round trip."""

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
from torchtitan.models.hyperclovax import build_model_config, HyperCLOVAXModel
from transformers import HyperCLOVAXConfig, HyperCLOVAXForCausalLM

# Copy of the released config.json.
CONFIG_DIR = Path(__file__).parent / "configs" / "HyperCLOVAX-SEED-Think-14B"

SEQ, VOCAB = 40, 128


def _check(test, hf, flavor, build_model_config):
    with tempfile.TemporaryDirectory() as tmp:
        hf.config.save_pretrained(tmp)
        cfg = build_model_config(
            flavor, parallelism=ParallelismConfig(), hf_assets_path=tmp
        )
    adapter = HyperCLOVAXModel.state_dict_adapter_cls(cfg, None)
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


def _released():
    return json.loads((CONFIG_DIR / "config.json").read_text())


def _build(**kwargs):
    return build_model_config(
        "14B",
        parallelism=ParallelismConfig(),
        hf_assets_path=str(CONFIG_DIR),
        **kwargs,
    )


def _tiny_hf(**kwargs):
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
        pad_token_id=0,
        eos_token_id=1,
        rope_parameters={"rope_type": "default", "rope_theta": 100000000.0},
        attention_multiplier=0.2,
        embedding_multiplier=10.0,
        residual_multiplier=0.7,
        logits_scaling=0.3,
        use_post_norm=True,
        attn_implementation="sdpa",
        dtype=torch.float32,
    )
    settings.update(kwargs)
    return _randomize_norms(HyperCLOVAXForCausalLM(HyperCLOVAXConfig(**settings)))


class TestHyperCLOVAX(unittest.TestCase):
    def test_released_14b(self):
        cfg = _build()
        self.assertEqual(len(cfg.layers), 38)
        attn = cfg.layers[0].attention
        self.assertEqual((attn.n_heads, attn.n_kv_heads, attn.head_dim), (48, 8, 128))
        self.assertEqual(attn.attention_multiplier, 0.0078125)
        self.assertEqual(cfg.lm_head.logits_scaling, 0.125)
        self.assertEqual(cfg.tok_embeddings.multiplier, 10.0)
        self.assertIsNotNone(cfg.layers[0].ffn_post_norm)
        with torch.device("meta"):
            ours = cfg.build()
            hf = HyperCLOVAXForCausalLM(HyperCLOVAXConfig.from_dict(_released()))
        self.assertEqual(
            sum(p.numel() for p in ours.parameters()),
            sum(p.numel() for p in hf.parameters()),
        )

    def test_logits_and_round_trip_match_hf(self):
        for name, extra in (
            ("post norm", {}),
            ("no post norm", dict(use_post_norm=False)),
        ):
            with self.subTest(name):
                _check(self, _tiny_hf(**extra), "14B", build_model_config)

    def test_every_state_is_placed_under_multiple_ranks(self):
        """FSDP distributes each parameter; an undeclared one fails at startup."""
        cfg = _build(seq_len=16)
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
