# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mistral Large 3: tiny random HF ``Mistral4ForCausalLM`` vs ours, through the released
checkpoint layout (per-expert tensors, FP8 block scales), and the export."""

import json
import os
import tempfile
import unittest
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.distributed.checkpoint import HuggingFaceStorageWriter
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, Shard
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.mistral_large3 import build_model_config, MistralLarge3Model
from torchtitan.models.mistral_large3.flavors import params_to_hf
from torchtitan_recipes.models import mistral_large3 as recipes
from transformers import Mistral4Config, Mistral4ForCausalLM

_SEQ = 40
_VOCAB = 128
_RTOL, _ATOL = 1e-4, 1e-5


def _params() -> dict:
    """A tiny params.json. Some matrices span several 128x128 FP8 blocks."""
    return {
        "dim": 256,
        "n_layers": 3,
        "n_heads": 4,
        "n_kv_heads": 4,
        "head_dim": 16,
        "hidden_dim": 192,
        "q_lora_rank": 24,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 64,
        "norm_eps": 1e-6,
        "vocab_size": _VOCAB,
        "tied_embeddings": False,
        "rope_theta": 10000.0,
        "max_position_embeddings": _SEQ,
        # Shorter than the sequence, so the llama-4 query scaling is active.
        "yarn": {
            "original_max_position_embeddings": 8,
            "factor": 5,
            "apply_scale": False,
            "beta": 32,
            "alpha": 1,
        },
        "llama_4_scaling": {"beta": 0.1, "original_max_position_embeddings": 8},
        "moe": {
            "expert_hidden_dim": 160,
            "first_k_dense_replace": 1,
            "num_experts": 6,
            "num_experts_per_tok": 3,
            "num_shared_experts": 1,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "route_every_n": 1,
            "routed_scale": 1.0,
            "expert_parallel": 1,
            "expert_model_parallel": 1,
        },
        "vision_encoder": {},
    }


def _hf_model() -> Mistral4ForCausalLM:
    config = Mistral4Config(
        **params_to_hf(_params()), attn_implementation="sdpa", dtype=torch.float32
    )
    torch.manual_seed(0)
    hf = Mistral4ForCausalLM(config).float().eval()
    # Constant initial values would hide a mixed-up mapping.
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
            else:
                p.normal_(0, 0.05)
            # The checkpoints hold bfloat16.
            p.copy_(p.bfloat16())
    return hf


_RELEASED = {
    "input_layernorm": "attention_norm",
    "post_attention_layernorm": "ffn_norm",
    "self_attn.q_a_proj": "attention.wq_a",
    "self_attn.q_a_layernorm": "attention.q_a_norm",
    "self_attn.q_b_proj": "attention.wq_b",
    "self_attn.kv_a_proj_with_mqa": "attention.wkv_a_with_mqa",
    "self_attn.kv_a_layernorm": "attention.kv_a_norm",
    "self_attn.kv_b_proj": "attention.wkv_b",
    "self_attn.o_proj": "attention.wo",
    "mlp.gate_proj": "feed_forward.w1",
    "mlp.down_proj": "feed_forward.w2",
    "mlp.up_proj": "feed_forward.w3",
    "mlp.gate": "gate",
    "mlp.shared_experts.gate_proj": "shared_experts.w1",
    "mlp.shared_experts.down_proj": "shared_experts.w2",
    "mlp.shared_experts.up_proj": "shared_experts.w3",
}
_ROOT = {
    "model.embed_tokens.weight": "tok_embeddings.weight",
    "model.norm.weight": "norm.weight",
    "lm_head.weight": "output.weight",
}


def _released(hf_tensors: dict) -> dict:
    """HF names and expert stacks -> the released names, one tensor per expert."""
    out = {}
    for name, value in hf_tensors.items():
        if name in _ROOT:
            out[_ROOT[name]] = value
            continue
        layer, rest = name.removeprefix("model.layers.").split(".", 1)
        prefix = f"layers.{layer}."
        if rest == "mlp.experts.gate_up_proj":
            for e, pair in enumerate(value):
                gate, up = pair.chunk(2)
                out[prefix + f"experts.{e}.w1.weight"] = gate
                out[prefix + f"experts.{e}.w3.weight"] = up
        elif rest == "mlp.experts.down_proj":
            for e, down in enumerate(value):
                out[prefix + f"experts.{e}.w2.weight"] = down
        else:
            module = rest.removesuffix(".weight")
            out[prefix + _RELEASED[module] + ".weight"] = value
    return {k: v.detach().contiguous() for k, v in out.items()}


_UNQUANTIZED = ("norm", "embeddings", "output", "gate.", "wq_a.", "wkv_a_with_mqa")


def _write_checkpoint(hf, path: Path, *, fp8: bool):
    """Write ``hf`` as a release; return the file tensors and dequantized values."""
    tensors, values = {}, {}
    for key, value in _released(dict(hf.named_parameters())).items():
        value = value.to(torch.bfloat16)
        if not fp8 or any(s in key for s in _UNQUANTIZED):
            tensors[key] = value
            values[key] = value.float()
            continue
        rows, cols = value.shape
        scale = torch.zeros((rows + 127) // 128, (cols + 127) // 128)
        q = torch.zeros_like(value, dtype=torch.float8_e4m3fn)
        dequantized = torch.zeros_like(value, dtype=torch.float32)
        for i in range(scale.shape[0]):
            for j in range(scale.shape[1]):
                block = (slice(i * 128, (i + 1) * 128), slice(j * 128, (j + 1) * 128))
                # A different magnitude per block, so a swapped scale shows.
                weight = value[block].float() * (1 + i + 2 * j)
                scale[i, j] = (weight.abs().max() / 448).to(torch.bfloat16)
                q[block] = (weight / scale[i, j]).to(torch.float8_e4m3fn)
                dequantized[block] = q[block].float() * scale[i, j]
        tensors[key] = q
        tensors[key.removesuffix(".weight") + ".weight_scale"] = scale.to(
            torch.bfloat16
        )
        values[key] = dequantized
    tensors["vision_language_adapter.w_in.weight"] = torch.ones(2, 2)
    names = sorted(tensors)
    weight_map = {}
    for i, shard in enumerate((names[::2], names[1::2]), 1):
        file = f"consolidated-{i:05d}-of-00002.safetensors"
        save_file({k: tensors[k] for k in shard}, path / file, {"format": "pt"})
        weight_map.update(dict.fromkeys(shard, file))
    (path / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    (path / "params.json").write_text(json.dumps(_params()))
    return tensors, values


def _build(path, attn_backend="sdpa", dtype=torch.float32):
    cfg = build_model_config(
        "large3_675b",
        parallelism=ParallelismConfig(),
        attn_backend=attn_backend,
        hf_assets_path=str(path),
    )
    adapter = MistralLarge3Model.state_dict_adapter_cls(cfg, str(path))
    model = cfg.build()
    model.init_states()
    # Parameters only: the RoPE cache stays fp32.
    for p in model.parameters():
        p.data = p.data.to(dtype)
    return model.eval(), adapter


def _load(model, adapter, path):
    """The trainer's HF initial-load path: to_hf -> dcp.load -> from_hf."""
    destination = adapter.to_hf(model.state_dict())
    dcp.load(destination, storage_reader=adapter.get_hf_storage_reader(str(path)))
    model.load_state_dict(adapter.from_hf(destination))


def _forward(model, ids, positions):
    return model(ids, positions, model._get_attention_metadata(positions))


def _ids(length, *, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(1, _VOCAB, (length,), generator=generator)


class TestMistralLarge3(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.hf = _hf_model()
        self.tensors, self.values = _write_checkpoint(self.hf, self.path, fp8=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_params_mapping(self):
        hf = params_to_hf(_params())
        self.assertEqual(hf["rope_parameters"]["attention_factor"], 1.0)
        self.assertNotIn("mscale_all_dim", hf["rope_parameters"])
        model, _ = _build(self.path)
        attention = model.config.layers[1].attention
        self.assertEqual(attention.scaling, 16**-0.5)
        for key, value in (
            ("surprise", 1),
            ("yarn", _params()["yarn"] | {"apply_scale": True}),
        ):
            with self.subTest(key), self.assertRaises(ValueError):
                params_to_hf(_params() | {key: value})

    def test_logits_and_gradients(self):
        ids = _ids(_SEQ + 1, seed=3)
        hf_logits = self.hf(ids[None, :-1], use_cache=False).logits[0]
        F.cross_entropy(hf_logits, ids[1:]).backward()
        hf_grads = _released({k: p.grad for k, p in self.hf.named_parameters()})
        model, adapter = _build(self.path)
        _load(model, adapter, self.path)
        logits = _forward(model, ids[:-1], torch.arange(_SEQ))
        torch.testing.assert_close(logits, hf_logits, rtol=_RTOL, atol=_ATOL)
        F.cross_entropy(logits, ids[1:]).backward()
        grads = adapter.from_hf(hf_grads)
        self.assertEqual(set(grads), {n for n, _ in model.named_parameters()})
        for name, p in model.named_parameters():
            torch.testing.assert_close(
                p.grad, grads[name], rtol=_RTOL, atol=_ATOL, msg=name
            )

    def test_logits_flex(self):
        # FlexAttention has no backward on CPU.
        model, adapter = _build(self.path, "flex")
        _load(model, adapter, self.path)
        ids = _ids(_SEQ, seed=3)
        with torch.no_grad():
            torch.testing.assert_close(
                _forward(model, ids, torch.arange(_SEQ)),
                self.hf(ids[None], use_cache=False).logits[0],
                rtol=_RTOL,
                atol=_ATOL,
            )

    def test_logits_bf16(self):
        """bf16 weights and math on both sides (CPU kernels)."""
        model, adapter = _build(self.path, dtype=torch.bfloat16)
        _load(model, adapter, self.path)
        for p in self.hf.parameters():
            p.data = p.data.to(torch.bfloat16)
        ids = _ids(_SEQ, seed=1)
        with torch.no_grad():
            expected = self.hf(ids[None], use_cache=False).logits[0]
            actual = _forward(model, ids, torch.arange(_SEQ))
        self.assertEqual(actual.dtype, torch.bfloat16)
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=2e-2)

    def test_fp8_load(self):
        _, values = _write_checkpoint(self.hf, self.path, fp8=True)
        for dtype in (torch.float32, torch.bfloat16):
            model, adapter = _build(self.path, dtype=dtype)
            _load(model, adapter, self.path)
            expected = adapter.from_hf(dict(values))
            for name, value in model.state_dict().items():
                if name in expected:
                    self.assertTrue(torch.equal(value, expected[name].to(dtype)), name)

    def test_from_raw_files_dict(self):
        tensors, values = _write_checkpoint(self.hf, self.path, fp8=True)
        _, adapter = _build(self.path)
        actual, expected = adapter.from_hf(tensors), adapter.from_hf(dict(values))
        self.assertEqual(set(actual), set(expected))
        for name, value in expected.items():
            self.assertTrue(torch.equal(actual[name].float(), value.float()), name)

    def test_export_round_trip(self):
        model, adapter = _build(self.path, dtype=torch.bfloat16)
        _load(model, adapter, self.path)
        out = adapter.to_hf_export(model.state_dict())
        released = {
            k: v for k, v in self.tensors.items() if not k.startswith("vision")
        }
        self.assertEqual(set(out), set(released))
        for name, value in released.items():
            self.assertTrue(torch.equal(out[name], value), name)

        # What the checkpointer writes, loaded again.
        export = self.path / "export"
        writer = HuggingFaceStorageWriter(
            str(export), fqn_to_index_mapping=adapter.fqn_to_index_mapping
        )
        dcp.save(out, storage_writer=writer)
        reloaded, _ = _build(self.path, dtype=torch.bfloat16)
        _load(reloaded, adapter, export)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(reloaded.state_dict()[name], value), name)


class TestMistralLarge3Recipes(unittest.TestCase):
    def test_moment_offload(self):
        with tempfile.TemporaryDirectory() as tmp:
            params = _params() | {"max_position_embeddings": 8192}
            (Path(tmp) / "params.json").write_text(json.dumps(params))
            for name, fraction in (
                ("pretrain", 1.0),
                ("cpt", 1.0),
                ("sft", 1.0),
                ("lora", 0.0),
            ):
                with self.subTest(name):
                    recipe = getattr(recipes, f"mistral_large_3_675b_{name}")
                    optimizer = recipe(tmp).optim.optimizer.optimizers[0]
                    self.assertEqual(optimizer.moment_cpu_offload_fraction, fraction)


def _sharded_worker(rank: int, path: str, init_file: str):
    """Load into and export from experts sharded over two ranks, on each dim."""
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2
    )
    mesh = init_device_mesh("cpu", (2,))
    model, adapter = _build(path, dtype=torch.bfloat16)
    reference, _ = _build(path, dtype=torch.bfloat16)
    _load(reference, adapter, path)
    reference_sd = reference.state_dict()
    export = adapter.to_hf_export(reference_sd)
    # Experts (dim 0) and the expert inner size.
    for dim in (0, 2):
        sharded = {
            k: distribute_tensor(v.clone(), mesh, [Shard(dim)])
            if ".experts_" in k
            else v.clone()
            for k, v in model.state_dict().items()
            if "rope" not in k
        }
        destination = adapter.to_hf(sharded)
        dcp.load(destination, storage_reader=adapter.get_hf_storage_reader(path))
        loaded = adapter.from_hf(destination)
        for name, value in loaded.items():
            if ".experts_" in name:
                assert torch.equal(value.full_tensor(), reference_sd[name]), name
        sharded_export = adapter.to_hf_export(sharded)
        mine = [k for k in sharded_export if ".experts." in k]
        assert len(mine) == sum(".experts." in k for k in export) // 2, len(mine)
        for name in mine:
            assert torch.equal(sharded_export[name], export[name]), (dim, name)
    dist.destroy_process_group()


class TestMistralLarge3Sharded(unittest.TestCase):
    def test_sharded_experts_load_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_checkpoint(_hf_model(), Path(tmp), fp8=True)
            mp.spawn(
                _sharded_worker, args=(tmp, os.path.join(tmp, "init")), nprocs=2
            )


if __name__ == "__main__":
    unittest.main()
