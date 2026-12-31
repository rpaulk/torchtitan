# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Nemotron 3: tiny random HF model vs ours, packed documents, the adapter and the flavors.

Attention runs through flex_attention.
"""

import glob
import json
import os
import socket
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.tensor import DTensor
from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import (
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed import parallelism_context as parallelism_context_module
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.base.module import Module
from torchtitan.models.common.ssd import ssd_scan
from torchtitan.models.nemotron3 import build_model_config, Nemotron3Model
from torchtitan.models.nemotron3.config import mtp_layer_types
from torchtitan.models.nemotron3.flavors import _create_config, _DEBUG_CONFIG
from torchtitan.models.nemotron3.mamba import causal_conv1d_torch
from transformers import NemotronHConfig, NemotronHForCausalLM

Nemotron3StateDictAdapter = Nemotron3Model.state_dict_adapter_cls
SEQ, VOCAB = 40, _DEBUG_CONFIG["vocab_size"]
# Folder holding the released nvidia checkpoints; the header test skips without it.
RELEASES_ROOT = os.environ.get("NEMOTRON3_RELEASES_ROOT", "")
RELEASES = {
    "4b": ("NVIDIA-Nemotron-3-Nano-4B-BF16", (3_973_556_832, 3_973_556_832)),
    "30b_a3b": (
        "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        (31_577_937_344, 3_580_073_408),
    ),
    "3.5_lightning_30b_a3b": (
        "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        (32_913_263_168, 3_698_100_800),
    ),
    "3_super_120b_a12b": (
        "NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
        (123_611_012_096, 13_015_079_936),
    ),
    "3_ultra_550b_a55b": (
        "NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
        (560_524_578_816, 56_998_383_616),
    ),
}


def _latent_settings() -> dict:
    """The debug model as 3 Super writes its config: latent MoE, MTP given as a pattern."""
    settings = dict(_DEBUG_CONFIG, moe_latent_size=24)
    del settings["mtp_layers_block_type"]
    settings["mtp_hybrid_override_pattern"] = "*E"
    return settings


def _config(flavor="debugmodel", parallelism=None, **kwargs):
    kwargs.setdefault("attn_backend", "flex")
    return build_model_config(
        flavor, parallelism=parallelism or ParallelismConfig(), **kwargs
    )


def _hf_config(settings=_DEBUG_CONFIG) -> NemotronHConfig:
    settings = dict(settings)
    del settings["model_type"]
    return NemotronHConfig(
        **settings, attn_implementation="sdpa", tie_word_embeddings=False
    )


def _hf_model(settings=_DEBUG_CONFIG) -> NemotronHForCausalLM:
    torch.manual_seed(0)
    hf = NemotronHForCausalLM(_hf_config(settings)).eval()
    with torch.no_grad():
        # Constant-initialized weights would hide a mapping mistake.
        for name, p in hf.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
            elif name.endswith(("dt_bias", ".D", "A_log", "conv1d.bias")):
                p.add_(torch.randn_like(p) * 0.3)
        for name, buffer in hf.named_buffers():
            if name.endswith("e_score_correction_bias"):
                buffer.uniform_(-0.2, 0.2)
    return hf


def _ours(hf_state_dict, settings=None):
    if settings is None:
        cfg = _config(seq_len=SEQ * 2)
    else:
        cfg = _create_config(settings, attn_backend="flex", seq_len=SEQ * 2)
    adapter = Nemotron3StateDictAdapter(cfg, None)
    model = cfg.build()
    model.init_states()
    missing, unexpected = model.load_state_dict(
        adapter.from_hf(dict(hf_state_dict)), strict=False
    )
    assert unexpected == []
    # transformers has no MTP head.
    assert all(name.startswith("mtp.") for name in missing), missing
    return model.eval(), adapter, cfg


def _run(model, ids, positions):
    with torch.no_grad():
        return model(ids, positions, model._get_attention_metadata(positions))


class _CausalAttention(Module):
    """SDPA stand-in for the remat gradient test: flex_attention has no CPU backward."""

    def forward(self, q, k, v, *, scale, enable_gqa, **kwargs):
        q, k, v = (t.transpose(0, 1)[None] for t in (q, k, v))
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa
        )
        return out[0].transpose(0, 1)


class TestNemotron3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hf = _hf_model()
        cls.model, cls.adapter, cls.cfg = _ours(cls.hf.state_dict())

    def test_every_state_declares_a_placement(self):
        # FSDP rejects plain tensors, so a missing declaration fails only in a distributed run.
        for name, module in self.model.named_modules():
            states = [n for n, _ in module.named_parameters(recurse=False)]
            states += [n for n, _ in module.named_buffers(recurse=False)]
            if not states:
                continue
            with self.subTest(module=name):
                self.assertIsNotNone(module._sharding_config)
                self.assertLessEqual(
                    set(states), set(module._sharding_config.state_shardings)
                )

    def test_logits_match_hf(self):
        ids = torch.randint(0, VOCAB, (SEQ,))
        with torch.no_grad():
            ref = self.hf(input_ids=ids[None], use_cache=False).logits[0]
        out = _run(self.model, ids, torch.arange(SEQ))
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

    def test_packed_documents_equal_each_alone(self):
        # Boundaries inside a chunk, on a chunk edge, and a one-token document.
        lengths = (13, 3, 1, 23)
        ids = torch.randint(0, VOCAB, (sum(lengths),))
        positions = torch.cat([torch.arange(n) for n in lengths])
        packed = _run(self.model, ids, positions)
        for out, doc in zip(packed.split(lengths), ids.split(lengths)):
            alone = _run(self.model, doc, torch.arange(len(doc)))
            torch.testing.assert_close(out, alone, rtol=1e-4, atol=1e-5)
            with torch.no_grad():
                ref = self.hf(input_ids=doc[None], use_cache=False).logits[0]
            torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

    def test_activation_remat_keeps_gradients(self):
        ids = torch.randint(0, VOCAB, (SEQ,))
        positions = torch.cat([torch.arange(13), torch.arange(SEQ - 13)])
        for policy in (DefaultActivationRematConfig, FullActivationRematConfig):
            with self.subTest(policy.__name__):
                model, _, _ = _ours(self.hf.state_dict())
                for layer in model.layers.values():
                    if layer.block_type == "attention":
                        layer.attention.inner_attention = _CausalAttention()
                metadata = model._get_attention_metadata(positions)
                model(ids, positions, metadata).sum().backward()
                expected = {n: p.grad for n, p in model.named_parameters()}
                model.zero_grad(set_to_none=True)
                policy().apply(model, block_container_fqns=["layers"])
                model(ids, positions, metadata).sum().backward()
                for name, p in model.named_parameters():
                    if name.startswith("mtp."):
                        self.assertIsNone(p.grad, name)
                    else:
                        torch.testing.assert_close(p.grad, expected[name], msg=name)

    def test_parameters_keep_their_dtype(self):
        cfg = _config(seq_len=SEQ)
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = cfg.build()
            model.init_states()
        finally:
            torch.set_default_dtype(previous)
        moe = next(
            layer.feed_forward
            for layer in model.layers.values()
            if layer.block_type == "moe"
        )
        # FSDP rejects mixed parameter dtypes.
        self.assertEqual({p.dtype for p in model.parameters()}, {torch.bfloat16})
        self.assertEqual(moe.gate.e_score_correction_bias.dtype, torch.float32)
        self.assertEqual(moe.experts.up_proj.dtype, torch.bfloat16)
        self.assertIn("weight", moe.gate._preserve_dtype_params)

    def test_release_layout_round_trips_and_loads_in_hf(self):
        model = _config(seq_len=SEQ).build()
        model.init_states()
        # MTP weights, which HF does not have, are random here.
        native = {
            **self.model.state_dict(),
            **{k: v for k, v in model.state_dict().items() if k.startswith("mtp.")},
        }
        release = self.adapter.to_hf(dict(native))
        for key in release:
            self.assertTrue(
                key.startswith(("backbone.", "mtp.")) or key == "lm_head.weight"
            )
        self.assertIn("backbone.layers.1.mixer.experts.7.up_proj.weight", release)
        self.assertIn("mtp.layers.0.eh_proj.weight", release)
        self.assertIn("mtp.layers.1.final_layernorm.weight", release)
        self.assertIn("mtp.layers.1.mixer.experts.0.down_proj.weight", release)

        back = self.adapter.from_hf(dict(release))
        self.assertEqual(set(back), set(native))
        for name, value in native.items():
            self.assertEqual(back[name].dtype, value.dtype)
            torch.testing.assert_close(back[name], value, rtol=0, atol=0)
        again = self.adapter.to_hf(back)
        self.assertEqual(set(again), set(release))
        for name, value in release.items():
            torch.testing.assert_close(again[name], value, rtol=0, atol=0)

        with tempfile.TemporaryDirectory() as folder:
            _hf_config().save_pretrained(folder)
            save_file(
                {k: v.contiguous().clone() for k, v in release.items()},
                os.path.join(folder, "model.safetensors"),
                metadata={"format": "pt"},
            )
            loaded = NemotronHForCausalLM.from_pretrained(
                folder, dtype=torch.float32, attn_implementation="sdpa"
            )
        expected = self.hf.state_dict()
        state = loaded.state_dict()
        self.assertEqual(set(state), set(expected))
        for name, value in expected.items():
            torch.testing.assert_close(state[name], value, rtol=0, atol=0)

    def test_adapter_rejects_unknown_and_incomplete_keys(self):
        release = self.adapter.to_hf(dict(self.model.state_dict()))
        with self.assertRaises(KeyError):
            self.adapter.from_hf(
                {**release, "backbone.layers.0.mixer.q_proj.weight": torch.zeros(1)}
            )
        with self.assertRaises(KeyError):
            self.adapter.from_hf({**release, "layers.0.norm.weight": torch.zeros(1)})
        del release["backbone.layers.1.mixer.experts.3.up_proj.weight"]
        with self.assertRaises(ValueError):
            self.adapter.from_hf(release)

    def test_counts_and_flops_leave_out_unused_weights(self):
        model = _config(seq_len=SEQ).build()
        total, active = self.cfg.get_parameter_counts(model)
        self.assertEqual(total, sum(p.numel() for p in model.parameters()))
        self.assertLess(active, total)
        positions = torch.arange(SEQ)
        inputs = {
            "positions": positions,
            "padding_mask": torch.zeros(SEQ, dtype=torch.bool),
        }
        with_mtp = self.cfg.build_flops_estimator(model, seq_len=SEQ)(inputs)
        cfg = _config(seq_len=SEQ)
        cfg.mtp = None
        without_mtp = cfg.build_flops_estimator(cfg.build(), seq_len=SEQ)(inputs)
        self.assertEqual(with_mtp, without_mtp)

    def test_unsupported_parallelism_and_settings(self):
        for name in ("tensor", "expert", "context"):
            with self.subTest(name=name), self.assertRaises(NotImplementedError):
                _config(parallelism=ParallelismConfig(**{f"{name}_parallel_degree": 2}))
        with self.assertRaises(ValueError):
            _config("4b")
        with self.assertRaises(ValueError):
            _config(seq_len=_DEBUG_CONFIG["max_position_embeddings"] + 1)

    def test_released_flavors_match_checkpoint_headers(self):
        for flavor, (name, counts) in RELEASES.items():
            folder = os.path.join(RELEASES_ROOT, name)
            if not os.path.isdir(folder):
                self.skipTest(f"{folder} is not available")
            with self.subTest(flavor=flavor):
                cfg = _config(flavor, hf_assets_path=folder)
                with torch.device("meta"):
                    model = cfg.build()
                self.assertEqual(cfg.get_parameter_counts(model), counts)
                ours = Nemotron3StateDictAdapter(cfg, folder).to_hf(model.state_dict())
                shapes = {}
                for path in glob.glob(os.path.join(folder, "*.safetensors")):
                    with safe_open(path, "pt") as f:
                        for key in f.keys():
                            shapes[key] = tuple(f.get_slice(key).get_shape())
                self.assertEqual({k: tuple(v.shape) for k, v in ours.items()}, shapes)


class TestLatentMoE(unittest.TestCase):
    """3 Super: routed experts between two latent projections."""

    @classmethod
    def setUpClass(cls):
        cls.settings = _latent_settings()
        cls.hf = _hf_model(cls.settings)
        cls.model, cls.adapter, cls.cfg = _ours(cls.hf.state_dict(), cls.settings)

    def test_config_builds_latent_experts_and_mtp_from_pattern(self):
        self.assertEqual(mtp_layer_types(self.settings), ["attention", "moe"])
        self.assertEqual(
            [l.block_type for l in self.cfg.mtp.layers], ["attention", "moe"]
        )
        moe = next(
            l.feed_forward for l in self.model.layers.values() if l.block_type == "moe"
        )
        self.assertEqual(tuple(moe.experts.up_proj.shape), (8, 32, 24))
        self.assertEqual(tuple(moe.fc1_latent_proj.weight.shape), (24, 64))
        self.assertEqual(tuple(moe.shared_experts.up_proj.weight.shape), (48, 64))

    def test_logits_match_hf(self):
        ids = torch.randint(0, VOCAB, (SEQ,))
        with torch.no_grad():
            ref = self.hf(input_ids=ids[None], use_cache=False).logits[0]
        out = _run(self.model, ids, torch.arange(SEQ))
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

    def test_latent_weights_round_trip_in_release_layout(self):
        release = self.adapter.to_hf(dict(self.model.state_dict()))
        for key in (
            "backbone.layers.1.mixer.fc1_latent_proj.weight",
            "backbone.layers.1.mixer.fc2_latent_proj.weight",
            "mtp.layers.1.mixer.fc1_latent_proj.weight",
        ):
            self.assertIn(key, release)
        back = self.adapter.from_hf(dict(release))
        for name, value in self.model.state_dict().items():
            torch.testing.assert_close(back[name], value, rtol=0, atol=0)


class TestLucioleConfig(unittest.TestCase):
    def test_attention_head_dim_is_the_head_width(self):
        """Luciole's config.json has no ``head_dim`` key."""
        settings = dict(_DEBUG_CONFIG)
        settings["attention_head_dim"] = settings.pop("head_dim")
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "config.json"), "w") as f:
                json.dump(settings, f)
            cfg = build_model_config(
                "luciole_8b", parallelism=ParallelismConfig(), hf_assets_path=tmp
            )
        attn = next(
            layer.attention
            for layer in cfg.layers
            if layer.block_type == "attention"
        )
        self.assertEqual(attn.head_dim, _DEBUG_CONFIG["head_dim"])


def _load_release_under_fsdp(rank, world_size, port, folder):
    """The trainer's HF load: ``to_hf`` on the sharded state, ``dcp.load``, ``from_hf``."""
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world_size),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
    )
    # The mesh is built on the GPU when there is one; this test is CPU only.
    parallelism_context_module.device_type = "cpu"
    dist.init_process_group("gloo")
    try:
        parallelism = ParallelismConfig()
        context = ParallelismContext(
            dp_replicate=1,
            dp_shard=world_size,
            cp=1,
            tp=1,
            pp=1,
            ep=1,
            world_size=world_size,
            enable_sequence_parallel=False,
        )
        context.build_mesh()
        cfg = _config(parallelism=parallelism, seq_len=SEQ)
        with context.activate_spmd(), torch.device("meta"):
            model = cfg.build()
        model.parallelize(
            parallelism_context=context,
            precision=PrecisionConfig(),
            parallelism=parallelism,
            local_compile=LocalCompileConfig(),
            activation_remat=None,
            dump_folder=folder,
        )
        with context.activate_spmd():
            model.to_empty(device="cpu")
            model.init_states()
        adapter = Nemotron3StateDictAdapter(cfg, folder)
        hf = adapter.to_hf(model.state_dict())
        dcp.load(hf, storage_reader=adapter.get_hf_storage_reader(folder, False))
        model.load_state_dict(adapter.from_hf(hf))

        expected = torch.load(os.path.join(folder, "expected.pt"))
        state = model.state_dict()
        assert set(state) == set(expected), set(state) ^ set(expected)
        for name, value in state.items():
            want = expected[name]
            if isinstance(value, DTensor):
                assert value.placements[0].is_shard(), (name, value.placements)
                want = want.chunk(world_size, value.placements[0].dim)[rank]
                value = value.to_local()
            torch.testing.assert_close(value, want, rtol=0, atol=0, msg=name)
    finally:
        dist.destroy_process_group()


class TestReleaseLoadUnderFSDP(unittest.TestCase):
    def test_each_rank_gets_its_shard_of_a_sharded_release(self):
        torch.manual_seed(3)
        model = _config(seq_len=SEQ).build()
        model.init_states()
        with torch.no_grad():
            # Distinct values everywhere, so a misplaced shard or expert shows.
            for p in model.parameters():
                p.copy_(torch.randn_like(p))
        native = model.state_dict()
        release = Nemotron3StateDictAdapter(_config(seq_len=SEQ), None).to_hf(
            dict(native)
        )
        names = sorted(release)
        with tempfile.TemporaryDirectory() as folder:
            weight_map = {}
            for i in range(3):
                shard = f"model-{i + 1:05d}-of-00003.safetensors"
                part = {k: release[k].contiguous().clone() for k in names[i::3]}
                save_file(part, os.path.join(folder, shard), metadata={"format": "pt"})
                weight_map.update(dict.fromkeys(part, shard))
            with open(os.path.join(folder, "model.safetensors.index.json"), "w") as f:
                json.dump({"metadata": {}, "weight_map": weight_map}, f)
            torch.save(dict(native), os.path.join(folder, "expected.pt"))
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            mp.spawn(_load_release_under_fsdp, args=(2, port, folder), nprocs=2)


class TestMambaKernels(unittest.TestCase):
    def _sequential(self, x, dt, A, B, C, D, seq):
        """Token-by-token recurrence, restarting the state at each document."""
        heads, groups = x.shape[2], B.shape[2]
        B, C = (t.repeat_interleave(heads // groups, dim=2) for t in (B, C))
        state = x.new_zeros(1, heads, x.shape[3], B.shape[-1])
        out = []
        for t in range(x.shape[1]):
            if t and seq[0, t] != seq[0, t - 1]:
                state = torch.zeros_like(state)
            step = dt[:, t]
            state = state * torch.exp(step * A)[..., None, None]
            state = state + (step[..., None] * x[:, t])[..., None] * B[:, t, :, None]
            out.append((state * C[:, t, :, None]).sum(-1) + D[:, None] * x[:, t])
        return torch.stack(out, 1)

    def test_chunk_scan_matches_recurrence_across_documents(self):
        g = torch.Generator().manual_seed(1)
        x = torch.randn(1, 37, 4, 3, generator=g)
        dt = torch.rand(1, 37, 4, generator=g) * 0.5
        A = -torch.rand(4, generator=g) * 2
        B, C = (torch.randn(1, 37, 2, 5, generator=g) for _ in range(2))
        D = torch.randn(4, generator=g)
        seq = torch.tensor([[0] * 5 + [1] * 17 + [2] + [3] * 14])
        expected = self._sequential(x, dt, A, B, C, D, seq)
        for chunk in (4, 8, 64):
            with self.subTest(chunk=chunk):
                out = ssd_scan(
                    x[0], dt[0], A, B[0], C[0], D, seq[0], chunk_size=chunk
                )[None]
                torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)

    def test_conv_restarts_at_each_document(self):
        g = torch.Generator().manual_seed(2)
        x = torch.randn(20, 6, generator=g)
        w, b = torch.randn(6, 4, generator=g), torch.randn(6, generator=g)
        seq = torch.tensor([0] * 7 + [1] * 2 + [2] * 11)
        alone = torch.cat(
            [
                causal_conv1d_torch(x[s], w, b)
                for s in (slice(0, 7), slice(7, 9), slice(9, 20))
            ]
        )
        torch.testing.assert_close(
            causal_conv1d_torch(x, w, b, seq), alone, rtol=1e-4, atol=1e-5
        )


if __name__ == "__main__":
    unittest.main()
