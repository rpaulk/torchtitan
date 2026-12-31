# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Arcee Trinity (AFMoE): tiny random HF models vs ours, and the adapter round trip.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.afm.trinity import AFMoEModel, build_model_config
from transformers import AfmoeConfig, AfmoeForCausalLM


def _build(path: Path, flavor: str, **kwargs):
    return build_model_config(
        flavor, parallelism=ParallelismConfig(), hf_assets_path=str(path), **kwargs
    )


class TestAFMoEAgainstHF(unittest.TestCase):
    def _models(self, *, seq: int, window: int, mup: bool, tmp: str):
        torch.manual_seed(0)
        config = AfmoeConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=96,
            moe_intermediate_size=32,
            num_hidden_layers=6,
            num_dense_layers=2,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=16,  # n_heads * head_dim != hidden_size, as released
            num_experts=6,
            num_experts_per_tok=3,
            num_shared_experts=1,
            route_scale=2.5,
            sliding_window=window,
            global_attn_every_n_layers=3,
            max_position_embeddings=seq,
            mup_enabled=mup,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
            attn_implementation="sdpa",
            dtype=torch.float32,
        )
        hf = AfmoeForCausalLM(config).float().eval()
        # Ones-initialized norms, a zero router and a zero bias would hide
        # mapping mistakes.
        with torch.no_grad():
            for name, p in hf.named_parameters():
                if name.endswith(("norm.weight",)):
                    p.uniform_(0.5, 1.5)
                elif name.endswith("expert_bias"):
                    p.normal_(std=0.1)
                else:
                    p.normal_(std=0.1)
        hf.save_pretrained(tmp)
        saved = json.loads((Path(tmp) / "config.json").read_text())
        saved.setdefault("load_balance_coeff", 0.001)
        (Path(tmp) / "config.json").write_text(json.dumps(saved))
        cfg = _build(Path(tmp), "26B", seq_len=seq)
        adapter = AFMoEModel.state_dict_adapter_cls(cfg, None)
        model = cfg.build()
        model.init_states()
        # The trainer's HF load: read our destination keys, then convert.
        destination = adapter.to_hf(dict(model.state_dict()))
        dcp.load(destination, storage_reader=adapter.get_hf_storage_reader(tmp))
        state = adapter.from_hf(destination)
        self.assertEqual(sorted(state), sorted(model.state_dict()))
        model.load_state_dict(state)
        return hf, model, adapter

    def _run(
        self,
        *,
        positions: torch.Tensor,
        window: int = 7,
        mup: bool = True,
    ):
        seq = len(positions)
        with tempfile.TemporaryDirectory() as tmp:
            hf, model, adapter = self._models(seq=seq, window=window, mup=mup, tmp=tmp)
            released = load_file(str(Path(tmp) / "model.safetensors"))

        # Exact round trip to the released names (one tensor per expert).
        back = adapter.to_hf(dict(model.state_dict()))
        self.assertIn("model.layers.2.mlp.experts.5.up_proj.weight", released)
        self.assertEqual(sorted(back), sorted(released))
        for name, value in released.items():
            self.assertTrue(torch.equal(back[name], value), name)
        # The released names and the stacked in-memory transformers state dict.
        state = model.state_dict()
        for source in (released, hf.state_dict()):
            again = adapter.from_hf(dict(source))
            self.assertEqual(sorted(again), sorted(state))
            for name, value in again.items():
                self.assertTrue(torch.equal(value, state[name]), name)

        ids = torch.randint(1, 128, (seq,))
        starts = (positions == 0).nonzero().flatten().tolist() + [seq]
        # HF sees each packed document on its own.
        with torch.no_grad():
            ref = torch.cat(
                [
                    hf(input_ids=ids[None, s:e], use_cache=False).logits[0]
                    for s, e in zip(starts[:-1], starts[1:], strict=True)
                ]
            )
            metadata = model._get_attention_metadata(positions)
            out = model(ids, positions, metadata)
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)

    def test_released_settings(self):
        self._run(positions=torch.arange(40))

    def test_packed_documents(self):
        self._run(positions=torch.cat([torch.arange(17), torch.arange(23)]))

    def test_without_mup(self):
        self._run(positions=torch.arange(24), mup=False)

    def test_bf16_no_further_from_fp32_than_hf(self):
        positions = torch.arange(40)
        with tempfile.TemporaryDirectory() as tmp:
            hf, model, _ = self._models(seq=40, window=7, mup=True, tmp=tmp)
        ids = torch.randint(1, 128, (40,))
        with torch.no_grad():
            ref = hf(input_ids=ids[None], use_cache=False).logits[0]
        hf.to(torch.bfloat16)
        for name, module in hf.named_modules():
            # As HF from_pretrained: _keep_in_fp32_modules.
            if name.rsplit(".", 1)[-1].endswith(("norm", "layernorm")):
                module.float()
        for p in model.parameters():
            p.data = p.data.bfloat16()
        metadata = model._get_attention_metadata(positions)
        with torch.no_grad():
            hf_bf16 = hf(input_ids=ids[None], use_cache=False).logits[0]
            out = model(ids, positions, metadata)
        self.assertLessEqual(
            (out.float() - ref).abs().mean(),
            1.5 * (hf_bf16.float() - ref).abs().mean(),
        )

    def test_unsupported_settings_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._models(seq=40, window=7, mup=True, tmp=tmp)
            path = Path(tmp) / "config.json"
            hf = json.loads(path.read_text())
            for change in (
                {"hidden_act": "gelu"},
                {"score_func": "softmax"},
                {"route_norm": False},
                {"attention_dropout": 0.1},
            ):
                with self.subTest(change=change):
                    path.write_text(json.dumps({**hf, **change}))
                    with self.assertRaises(NotImplementedError):
                        _build(Path(tmp), "26B")
        with self.assertRaisesRegex(ValueError, "hf_assets_path"):
            build_model_config("26B", parallelism=ParallelismConfig())


if __name__ == "__main__":
    unittest.main()
