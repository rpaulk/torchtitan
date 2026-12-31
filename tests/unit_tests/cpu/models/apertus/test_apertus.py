# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Apertus: tiny random HF model vs ours, and the adapter round trip."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore
from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.apertus import ApertusModel, build_model_config
from torchtitan.models.apertus.flavors import make_model_config
from transformers import ApertusConfig, ApertusForCausalLM
from transformers.models.apertus1p5.configuration_apertus1p5 import Apertus1p5TextConfig
from transformers.models.apertus1p5.modeling_apertus1p5 import Apertus1p5TextForCausalLM


# Copy of the released config.json.
CONFIG_DIR = Path(__file__).parent / "configs" / "Apertus-8B-2509"


def _released() -> dict:
    return json.loads((CONFIG_DIR / "config.json").read_text())


def _build(hf: dict, **kwargs):
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "config.json").write_text(json.dumps(hf))
        return build_model_config(
            "8B", parallelism=ParallelismConfig(), hf_assets_path=tmp, **kwargs
        )


class TestApertus(unittest.TestCase):
    def test_settings_follow_config_json(self):
        hf = _released()
        hf.update(
            num_hidden_layers=2,
            intermediate_size=64,
            rms_norm_eps=1e-3,
            pad_token_id=5,
            max_position_embeddings=512,
            rope_theta=1234,
        )
        hf["rope_scaling"].update(
            factor=4.0,
            low_freq_factor=2.0,
            high_freq_factor=3.0,
            original_max_position_embeddings=128,
        )
        cfg = _build(hf)
        self.assertEqual(len(cfg.layers), 2)
        rope = cfg.layers[0].attention.rope
        self.assertEqual(rope.theta, 1234)
        self.assertEqual(
            (
                rope.scaling.factor,
                rope.scaling.low_freq_factor,
                rope.scaling.high_freq_factor,
                rope.scaling.original_max_position_embeddings,
            ),
            (4.0, 2.0, 3.0, 128),
        )
        self.assertEqual(cfg.norm.eps, 1e-3)
        self.assertEqual(cfg.tok_embeddings.padding_idx, 5)
        self.assertEqual(cfg.max_context_length, 512)
        with self.assertRaisesRegex(ValueError, "exceeds max context"):
            _build(hf, seq_len=513)

    def test_transformers5_rope_parameters(self):
        released = _released()
        saved = ApertusConfig.from_dict(dict(released)).to_dict()
        self.assertIn("rope_parameters", saved)
        self.assertEqual(
            _build(released).layers[0].attention.rope,
            _build(saved).layers[0].attention.rope,
        )

    def test_missing_hf_assets_path(self):
        with self.assertRaisesRegex(ValueError, "hf_assets_path"):
            build_model_config("8B", parallelism=ParallelismConfig())

    def test_tensor_parallel_rejected(self):
        with self.assertRaisesRegex(ValueError, "no TP sharding"):
            build_model_config(
                "8B", parallelism=ParallelismConfig(tensor_parallel_degree=2)
            )

    def test_parallelize_rejects_tensor_parallel(self):
        """Parallelism overridden after the config was built is still rejected."""
        with torch.device("meta"):
            model = _build(_released() | {"num_hidden_layers": 1}, seq_len=16).build()
        with self.assertRaisesRegex(ValueError, "no TP sharding"):
            model.parallelize(
                parallelism_context=None,
                precision=PrecisionConfig(),
                parallelism=ParallelismConfig(tensor_parallel_degree=2),
                local_compile=LocalCompileConfig(),
                activation_remat=None,
                dump_folder="",
            )

    def test_logits_and_round_trip_match_hf(self):
        torch.manual_seed(0)
        seq, vocab, original = 40, 128, 16
        hf = (
            ApertusForCausalLM(
                ApertusConfig(
                    vocab_size=vocab,
                    hidden_size=64,
                    intermediate_size=96,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    rms_norm_eps=1e-5,
                    max_position_embeddings=seq,
                    pad_token_id=3,
                    rope_parameters={
                        "rope_type": "llama3",
                        "rope_theta": 12_000_000,
                        "factor": 8.0,
                        "low_freq_factor": 1.0,
                        "high_freq_factor": 4.0,
                        "original_max_position_embeddings": original,
                    },
                    tie_word_embeddings=False,
                    attn_implementation="sdpa",
                    dtype=torch.float32,
                )
            )
            .float()
            .eval()
        )
        # Ones-initialized norms would hide a permutation mistake.
        with torch.no_grad():
            for name, p in hf.named_parameters():
                if "norm" in name:
                    p.uniform_(0.5, 1.5)
                if "alpha" in name:
                    p.uniform_(-0.5, 0.5)

        cfg = make_model_config(
            "flex",
            seq_len=seq,
            parallelism=ParallelismConfig(),
            dim=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            hidden_dim=96,
            vocab_size=vocab,
            original_seq_len=original,
        )
        adapter = ApertusModel.state_dict_adapter_cls(cfg, None)
        model = cfg.build()
        model.init_states()
        missing, unexpected = model.load_state_dict(
            adapter.from_hf(dict(hf.state_dict())), strict=False
        )
        self.assertEqual(unexpected, [])
        self.assertEqual(
            [n for n in missing if n in dict(model.named_parameters())], []
        )
        model.eval()

        ids = torch.randint(4, vocab, (1, seq))
        positions = torch.arange(seq)
        with torch.no_grad():
            ref = hf(input_ids=ids, use_cache=False).logits[0]
            out = model(ids[0], positions, model._get_attention_metadata(positions))
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

        back = adapter.to_hf(dict(model.state_dict()))
        for name, value in hf.state_dict().items():
            torch.testing.assert_close(back[name], value, rtol=0, atol=0)

    def test_every_state_is_placed_under_multiple_ranks(self):
        """FSDP distributes each parameter; an undeclared one fails at startup."""
        cfg = make_model_config(
            "flex",
            seq_len=16,
            parallelism=ParallelismConfig(),
            dim=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            hidden_dim=96,
            vocab_size=128,
        )
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
        self.addCleanup(dist.destroy_process_group)
        context = ParallelismContext(
            dp_replicate=1,
            dp_shard=4,
            cp=1,
            tp=1,
            pp=1,
            ep=1,
            world_size=4,
            enable_sequence_parallel=False,
        )
        with mock.patch(
            "torchtitan.distributed.parallelism_context.device_type", "cpu"
        ):
            context.build_mesh()
        with context.activate_spmd(), torch.device("meta"):
            model = cfg.build()
            model._parallelize(context)
        # FSDP needs every parameter placed, so each owning module must declare it.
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


class TestApertus15(unittest.TestCase):
    """Apertus 1.5: nested text config, pruned LM head, tokenizer weights skipped."""

    def test_text_path_matches_hf(self):
        torch.manual_seed(0)
        text = dict(
            vocab_size=160,
            output_vocab_size=128,
            hidden_size=64,
            intermediate_size=96,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
            tie_word_embeddings=False,
            pad_token_id=3,
        )
        config = Apertus1p5TextConfig(**text)
        config._attn_implementation = "sdpa"
        hf = Apertus1p5TextForCausalLM(config).eval()
        with torch.no_grad():
            for name, p in hf.named_parameters():
                if "norm" in name or "act_fn" in name:
                    p.uniform_(0.5, 1.5)
        hf_config = {
            "model_type": "apertus1p5",
            "text_config": {**config.to_dict(), "model_type": "apertus1p5_text"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "config.json").write_text(json.dumps(hf_config))
            # The released index has shard files without a number.
            Path(tmp, "model.safetensors.index.json").write_text(
                json.dumps(
                    {"weight_map": {"lm_head.weight": "model-vision.safetensors"}}
                )
            )
            cfg = build_model_config(
                "1.5-8B",
                parallelism=ParallelismConfig(),
                hf_assets_path=tmp,
                attn_backend="flex",
            )
            adapter = ApertusModel.state_dict_adapter_cls(cfg, tmp)
            # The 70B release differs in sizes only, all read from config.json.
            large = build_model_config(
                "1.5-70B", parallelism=ParallelismConfig(), hf_assets_path=tmp
            )
        self.assertEqual(large.vocab_size, 128)
        self.assertEqual(large.tok_embeddings.num_embeddings, 160)
        self.assertEqual(cfg.vocab_size, 128)
        self.assertEqual(cfg.tok_embeddings.num_embeddings, 160)

        released = {
            ("model.language_model." + k.removeprefix("model."))
            if k.startswith("model.")
            else k: v
            for k, v in hf.state_dict().items()
        }
        model = cfg.build()
        model.init_states()
        tokenizers = {
            "model.vision_tokenizer.x": torch.zeros(1),
            "model.audio_tokenizer.layers.0.x": torch.zeros(1),
        }
        missing, unexpected = model.load_state_dict(
            adapter.from_hf({**released, **tokenizers}), strict=False
        )
        self.assertEqual(unexpected, [])
        self.assertEqual(
            [n for n in missing if n in dict(model.named_parameters())], []
        )

        # Ids past the pruned head are valid inputs.
        ids = torch.randint(0, 160, (24,))
        positions = torch.arange(24)
        with torch.no_grad():
            ref = hf(input_ids=ids[None], use_cache=False).logits[0]
            out = model.eval()(ids, positions, model._get_attention_metadata(positions))
        self.assertEqual(out.shape, (24, 128))
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

        back = adapter.to_hf(dict(model.state_dict()))
        self.assertEqual(set(back), set(released))
        for name, value in released.items():
            torch.testing.assert_close(back[name], value, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
