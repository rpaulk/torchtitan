# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mistral 4: tiny random HF model vs ours, the adapter round trip and FP8 loading."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from safetensors.torch import save_file
from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.mistral4 import build_model_config, Mistral4Model
from torchtitan.models.mistral4.flavors import make_model_config
from transformers import Mistral4Config, Mistral4ForCausalLM

_SEQ = 40
_VOCAB = 128
_RTOL, _ATOL = 1e-4, 1e-5


def _hf_config(**overrides) -> Mistral4Config:
    settings = dict(
        vocab_size=_VOCAB,
        hidden_size=64,
        intermediate_size=96,
        moe_intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_routed_experts=8,
        num_experts_per_tok=3,
        n_shared_experts=1,
        q_lora_rank=24,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=16,
        max_position_embeddings=_SEQ,
        pad_token_id=0,
        # original_max_position_embeddings is shorter than the sequence, so the
        # llama-4 query scaling is active.
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 10000.0,
            "factor": 4.0,
            "original_max_position_embeddings": 8,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "llama_4_scaling_beta": 0.1,
        },
        attn_implementation="sdpa",
        dtype=torch.float32,
    )
    settings.update(overrides)
    return Mistral4Config(**settings)


def _hf_model(config, seed=0):
    torch.manual_seed(seed)
    hf = Mistral4ForCausalLM(config).float().eval()
    # Constant initial values would hide a mixed-up mapping.
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
            elif name.endswith("bias"):
                p.uniform_(-0.1, 0.1)
            else:
                p.normal_(0, 0.1)
    return hf


def _config(hf_config, attn_backend="sdpa"):
    return make_model_config(
        hf_config.to_dict(),
        attn_backend,
        seq_len=_SEQ,
        parallelism=ParallelismConfig(),
    )


def _cast_params(model, dtype):
    """Cast the parameters only: the RoPE cache stays fp32."""
    for p in model.parameters():
        p.data = p.data.to(dtype)


def _models(attn_backend="sdpa", dtype=torch.float32, **overrides):
    config = _hf_config(**overrides)
    hf = _hf_model(config)
    _cast_params(hf, dtype)
    cfg = _config(config, attn_backend)
    adapter = Mistral4Model.state_dict_adapter_cls(cfg, None)
    model = cfg.build()
    model.init_states()
    _cast_params(model, dtype)
    model.load_state_dict(adapter.from_hf(dict(hf.state_dict())))
    return hf, model.eval(), adapter


def _forward(model, ids, positions):
    return model(ids, positions, model._get_attention_metadata(positions))


def _ids(length, *, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(1, _VOCAB, (length,), generator=generator)


class TestMistral4Parity(unittest.TestCase):
    def _check_logits(self, hf, model):
        ids = _ids(_SEQ, seed=1)
        with torch.no_grad():
            expected = hf(ids[None], use_cache=False).logits[0]
            actual = _forward(model, ids, torch.arange(_SEQ))
        torch.testing.assert_close(actual, expected, rtol=_RTOL, atol=_ATOL)

    def test_logits(self):
        for attn_backend in ("sdpa", "flex"):
            with self.subTest(attn_backend=attn_backend):
                hf, model, _ = _models(attn_backend)
                self._check_logits(hf, model)

    def test_logits_config_variants(self):
        variants = {
            "no_q_lora": dict(q_lora_rank=None),
            "dense_first_layer": dict(first_k_dense_replace=1),
            "expert_groups": dict(n_group=4, topk_group=2, num_experts_per_tok=3),
            "no_norm_topk": dict(norm_topk_prob=False, routed_scaling_factor=2.0),
            "not_interleaved": dict(rope_interleave=False),
            "bias_tied": dict(attention_bias=True, tie_word_embeddings=True),
        }
        for name, overrides in variants.items():
            with self.subTest(name):
                hf, model, _ = _models(**overrides)
                self._check_logits(hf, model)

    def test_logits_bf16(self):
        """bf16 weights and math on both sides (CPU kernels)."""
        hf, model, _ = _models(dtype=torch.bfloat16)
        ids = _ids(_SEQ, seed=1)
        with torch.no_grad():
            expected = hf(ids[None], use_cache=False).logits[0]
            actual = _forward(model, ids, torch.arange(_SEQ))
        self.assertEqual(actual.dtype, torch.bfloat16)
        # One bf16 ulp at these magnitudes is ~4e-3: kernel rounding only.
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=2e-2)

    def test_packed_documents_match_separate(self):
        for attn_backend in ("sdpa", "flex"):
            with self.subTest(attn_backend=attn_backend):
                hf, model, _ = _models(attn_backend)
                lengths = (17, 23)
                ids = _ids(sum(lengths), seed=2)
                positions = torch.cat([torch.arange(n) for n in lengths])
                with torch.no_grad():
                    actual = _forward(model, ids, positions)
                    expected = torch.cat(
                        [
                            hf(doc[None], use_cache=False).logits[0]
                            for doc in ids.split(lengths)
                        ]
                    )
                torch.testing.assert_close(actual, expected, rtol=_RTOL, atol=_ATOL)

    def test_gradients(self):
        hf, model, adapter = _models()
        ids = _ids(_SEQ + 1, seed=3)
        logits = _forward(model, ids[:-1], torch.arange(_SEQ))
        F.cross_entropy(logits, ids[1:]).backward()
        hf_logits = hf(ids[None, :-1], use_cache=False).logits[0]
        F.cross_entropy(hf_logits, ids[1:]).backward()
        grads = adapter.from_hf({k: p.grad for k, p in hf.named_parameters()})
        self.assertEqual(set(grads), {n for n, _ in model.named_parameters()})
        for name, p in model.named_parameters():
            torch.testing.assert_close(
                p.grad, grads[name], rtol=_RTOL, atol=_ATOL, msg=name
            )

    def test_round_trip(self):
        hf, model, adapter = _models()
        hf_sd = hf.state_dict()
        back = adapter.to_hf(model.state_dict())
        self.assertEqual(set(back), set(hf_sd))
        for name, value in hf_sd.items():
            self.assertTrue(torch.equal(back[name], value), name)

    def test_parameter_count(self):
        hf, model, _ = _models()
        self.assertEqual(
            sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in hf.parameters()),
        )

    def test_init_matches_hf_conventions(self):
        _, model, _ = _models()
        model.init_states()
        self.assertEqual(model.tok_embeddings.weight[0].abs().sum().item(), 0)
        self.assertTrue(bool((model.norm.weight == 1).all()))


def _quantize(weight):
    """Per-tensor e4m3 weight and scale, as in the released checkpoints."""
    scale = weight.abs().amax() / torch.finfo(torch.float8_e4m3fn).max
    return (weight / scale).to(torch.float8_e4m3fn), scale.to(torch.bfloat16)


def _fp8_checkpoint(hf, path):
    """Write ``hf`` in the released layout: multimodal names, FP8, two shards."""
    tensors, dequantized = {}, {}
    for name, value in hf.state_dict().items():
        key = "language_model." + name
        value = value.to(torch.bfloat16)
        if name.endswith(("mlp.experts.gate_up_proj", "mlp.experts.down_proj")):
            pairs = [_quantize(v) for v in value]
        elif "shared_experts" in name or (
            "self_attn" in name and "proj" in name and name.endswith(".weight")
        ):
            q, scale = _quantize(value)
            tensors[key] = q
            tensors[key.removesuffix(".weight") + ".weight_scale_inv"] = scale
            tensors[key.removesuffix(".weight") + ".activation_scale"] = scale.clone()
            dequantized[name] = q.float() * scale.float()
            continue
        else:
            tensors[key] = value.contiguous()
            dequantized[name] = value.float()
            continue
        q = torch.stack([p[0] for p in pairs])
        scale = torch.stack([p[1] for p in pairs]).reshape(-1, 1, 1)
        tensors[key] = q
        tensors[key + "_scale_inv"] = scale
        tensors[key + "_activation_scale"] = scale.flatten().clone()
        dequantized[name] = q.float() * scale.float()
    tensors["vision_tower.weight"] = torch.ones(2, dtype=torch.bfloat16)
    names = sorted(tensors)
    weight_map = {}
    for i, shard in enumerate((names[::2], names[1::2]), 1):
        file = f"model-{i:05d}-of-00002.safetensors"
        save_file({k: tensors[k] for k in shard}, path / file, {"format": "pt"})
        weight_map.update(dict.fromkeys(shard, file))
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    return tensors, dequantized


class TestMistral4FP8Checkpoint(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        config = _hf_config()
        hf = _hf_model(config)
        self.tensors, self.dequantized = _fp8_checkpoint(hf, self.path)
        (self.path / "config.json").write_text(
            json.dumps({"model_type": "mistral3", "text_config": config.to_dict()})
        )
        self.cfg = build_model_config(
            "small4_119b",
            parallelism=ParallelismConfig(),
            seq_len=_SEQ,
            attn_backend="sdpa",
            hf_assets_path=str(self.path),
        )
        self.adapter = Mistral4Model.state_dict_adapter_cls(self.cfg, str(self.path))
        self.model = self.cfg.build()
        self.model.init_states()

    def tearDown(self):
        self.tmp.cleanup()

    def _expected(self):
        return self.adapter.from_hf(dict(self.dequantized))

    def test_storage_reader_load(self):
        """The trainer's HF initial-load path: to_hf -> dcp.load -> from_hf."""
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                _cast_params(self.model, dtype)
                destination = self.adapter.to_hf(self.model.state_dict())
                self.assertIn("language_model.lm_head.weight", destination)
                dcp.load(
                    destination,
                    storage_reader=self.adapter.get_hf_storage_reader(str(self.path)),
                )
                self.model.load_state_dict(self.adapter.from_hf(destination))
                for name, value in self._expected().items():
                    self.assertTrue(
                        torch.equal(self.model.state_dict()[name], value.to(dtype)),
                        name,
                    )

    def test_from_raw_files_dict(self):
        actual = self.adapter.from_hf(dict(self.tensors))
        expected = self._expected()
        self.assertEqual(set(actual), set(expected))
        for name, value in expected.items():
            self.assertTrue(torch.equal(actual[name].float(), value.float()), name)

    def test_unsupported_parallelism_rejected(self):
        for degree in (
            "tensor_parallel_degree",
            "context_parallel_degree",
            "expert_parallel_degree",
        ):
            with self.subTest(degree=degree):
                with self.assertRaisesRegex(ValueError, degree):
                    build_model_config(
                        "small4_119b",
                        parallelism=ParallelismConfig(**{degree: 2}),
                        hf_assets_path=str(self.path),
                    )

    def test_parallelize_rejects_unsupported_parallelism(self):
        """Parallelism overridden after the config was built is still rejected."""
        with torch.device("meta"):
            model = self.cfg.build()
        with self.assertRaisesRegex(ValueError, "context_parallel_degree"):
            model.parallelize(
                parallelism_context=None,
                precision=PrecisionConfig(),
                parallelism=ParallelismConfig(context_parallel_degree=2),
                local_compile=LocalCompileConfig(),
                activation_remat=None,
                dump_folder="",
            )

    def test_export_keeps_vision(self):
        self.adapter.export_source_path = str(self.path)
        out = self.adapter.to_hf_export(self.model.state_dict())
        self.assertIn("vision_tower.weight", out)
        self.assertIn("language_model.model.layers.0.mlp.gate.weight", out)


if __name__ == "__main__":
    unittest.main()
