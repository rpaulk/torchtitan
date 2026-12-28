# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Cohere2 MoE (Command A+): tiny random HF models vs ours, and the adapter round trip.

``configs/command-a-plus-05-2026-bf16/config.json`` is the released file. The tiny
HF models are the same ``cohere2_vision`` wrapper, so ``save_pretrained`` writes
the released names (one tensor per expert, plus vision weights to skip).
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file
from tests.unit_tests.cpu.models.cohere2.test_cohere2 import _dense_attention
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.cohere2_moe import build_model_config, Cohere2MoEModel
from torchtitan.models.cohere2_moe.flavors import SLIDING
from torchtitan.models.common.attention import (
    FlexInnerAttention,
    SlidingWindowFlexInnerAttention,
)
from transformers import (
    Cohere2MoeConfig,
    Cohere2VisionConfig,
    Cohere2VisionForConditionalGeneration,
    SiglipVisionConfig,
)

CONFIG_DIR = Path(__file__).parent / "configs" / "command-a-plus-05-2026-bf16"
# The released safetensors index's total_parameters (218,750,277,872), less the
# vision tower and projector.
TEXT_PARAMETERS = 218_254_938_112


def _released() -> dict:
    return json.loads((CONFIG_DIR / "config.json").read_text())


def _build(hf: dict, **kwargs):
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "config.json").write_text(json.dumps(hf))
        return build_model_config(
            "218B", parallelism=ParallelismConfig(), hf_assets_path=tmp, **kwargs
        )


class TestCohere2MoEConfig(unittest.TestCase):
    def test_released_flavor(self):
        cfg = _build(_released())
        self.assertEqual(len(cfg.layers), 32)
        self.assertEqual((cfg.dim, cfg.vocab_size), (4096, 262144))
        self.assertEqual(cfg.max_context_length, 200000)
        self.assertTrue(cfg.enable_weight_tying)
        attn = cfg.layers[0].attention
        self.assertEqual((attn.n_heads, attn.n_kv_heads, attn.head_dim), (128, 8, 128))
        self.assertEqual(attn.inner_attention.sliding_window_size, 4096)
        self.assertEqual(attn.rope.theta, 50000)
        self.assertEqual(
            [layer.attention.rope is not None for layer in cfg.layers],
            [True, True, True, False] * 8,
        )
        moe = cfg.layers[0].feed_forward
        self.assertEqual((moe.num_experts, moe.router.top_k), (128, 8))
        self.assertTrue(moe.router.route_norm)
        self.assertIsNone(moe.load_balance_coeff)
        self.assertEqual(moe.output_scale, 0.5)
        self.assertEqual(moe.routed_experts.w13.out_features, 4096)
        self.assertEqual(moe.shared_experts.w13.out_features, 16384)

    def test_parameter_count_matches_release(self):
        with torch.device("meta"):
            model = _build(_released()).build()
        self.assertEqual(sum(p.numel() for p in model.parameters()), TEXT_PARAMETERS)

    def test_unsupported_settings_raise(self):
        hf = _released()
        for change in (
            {"hidden_act": "gelu"},
            {"attention_dropout": 0.1},
            {"rope_parameters": {"rope_type": "yarn", "rope_theta": 1.0}},
        ):
            with self.subTest(change=change):
                with self.assertRaises(NotImplementedError):
                    _build({**hf, "text_config": {**hf["text_config"], **change}})
        with self.assertRaisesRegex(ValueError, "hf_assets_path"):
            build_model_config("218B", parallelism=ParallelismConfig())


class TestCohere2MoEAgainstHF(unittest.TestCase):
    def _run(
        self,
        *,
        positions: torch.Tensor | None = None,
        tie: bool = True,
        bias: bool = False,
        first_k_dense: int = 0,
        combination: str = "average",
        selection: str = "sigmoid",
        norm_topk: bool = True,
        shared: int = 2,
        rms_norm_eps: float | None = None,
    ):
        torch.manual_seed(0)
        positions = torch.arange(40) if positions is None else positions
        seq, vocab, window = len(positions), 128, 7
        # As released: the lists are derived by transformers from these settings.
        text = dict(
            vocab_size=vocab,
            hidden_size=64,
            intermediate_size=48,
            prefix_dense_intermediate_size=80,
            first_k_dense_replace=first_k_dense,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=16,
            num_experts=6,
            num_experts_per_tok=3,
            num_shared_experts=shared,
            shared_expert_combination_strategy=combination,
            expert_selection_fn=selection,
            norm_topk_prob=norm_topk,
            logit_scale=0.5,
            layer_norm_eps=1e-5,
            rms_norm_eps=rms_norm_eps,
            max_position_embeddings=seq,
            sliding_window=window,
            sliding_window_pattern=3,
            pad_token_id=0,
            eos_token_id=2,
            bos_token_id=1,
            attention_bias=bias,
            tie_word_embeddings=tie,
            rope_parameters={"rope_type": "default", "rope_theta": 50000},
        )
        config = Cohere2VisionConfig(
            text_config=Cohere2MoeConfig(**text),
            vision_config=SiglipVisionConfig(
                hidden_size=16,
                intermediate_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                image_size=16,
                patch_size=8,
            ),
            alignment_intermediate_size=32,
            tie_word_embeddings=tie,
            attn_implementation="sdpa",
            dtype=torch.float32,
        )
        hf = Cohere2VisionForConditionalGeneration(config).float().eval()
        # Ones-initialized norms and zero biases would hide mapping mistakes.
        with torch.no_grad():
            for name, p in hf.named_parameters():
                if "layernorm" in name or name.endswith("norm.weight"):
                    p.uniform_(0.5, 1.5)
                if name.endswith("bias") or ".mlp.experts." in name:
                    p.normal_(std=0.1)
                if name.endswith("mlp.gate.weight"):
                    p.normal_(std=0.2)

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        hf.save_pretrained(tmp.name)
        released = load_file(str(Path(tmp.name) / "model.safetensors"))

        hf_text = json.loads((Path(tmp.name) / "config.json").read_text())
        with torch.device("cpu"):
            cfg = build_model_config(
                "218B",
                parallelism=ParallelismConfig(),
                hf_assets_path=tmp.name,
                seq_len=seq,
            )
        self.assertEqual(
            [layer.attention.rope is not None for layer in cfg.layers],
            [
                kind == SLIDING or mlp == "dense"
                for kind, mlp in zip(
                    config.text_config.layer_types,
                    config.text_config.mlp_layer_types,
                    strict=True,
                )
            ],
        )
        self.assertIn("text_config", hf_text)

        adapter = Cohere2MoEModel.state_dict_adapter_cls(cfg, None)
        model = cfg.build()
        model.init_states()

        # The trainer's HF load: read our destination keys, then convert.
        destination = adapter.to_hf(dict(model.state_dict()))
        dcp.load(destination, storage_reader=adapter.get_hf_storage_reader(tmp.name))
        state = adapter.from_hf(destination)
        self.assertEqual(sorted(state), sorted(model.state_dict()))
        model.load_state_dict(state)

        # Exact round trip to the released text tensors.
        back = adapter.to_hf(dict(model.state_dict()))
        expected = {
            k: v
            for k, v in released.items()
            if k.startswith("model.language_model.") or k == "lm_head.weight"
        }
        self.assertLess(len(expected), len(released))  # vision weights skipped
        self.assertEqual(sorted(back), sorted(expected))
        for name, value in expected.items():
            self.assertTrue(torch.equal(back[name], value), name)
        # from_hf of the released names gives the same weights, and so does the
        # stacked in-memory transformers state dict.
        for source in (released, hf.state_dict()):
            again = adapter.from_hf(dict(source))
            self.assertEqual(sorted(again), sorted(state))
            for name, value in again.items():
                self.assertTrue(torch.equal(value, state[name]), name)

        # Includes the pad token, whose embedding row gets no lookup gradient.
        ids = torch.randint(1, vocab, (seq,))
        ids[3] = 0
        labels = torch.randint(1, vocab, (seq,))
        # HF sees each packed document on its own.
        starts = (positions == 0).nonzero().flatten().tolist() + [seq]
        ref = torch.cat(
            [
                hf(input_ids=ids[None, s:e], use_cache=False).logits[0]
                for s, e in zip(starts[:-1], starts[1:], strict=True)
            ]
        )
        # Cohere2MoeForCausalLM multiplies by logit_scale; the vision wrapper does
        # not (the released value is 1.0, so both agree on Command A+).
        ref = ref * config.text_config.logit_scale
        metadata = model._get_attention_metadata(positions)
        with torch.no_grad():
            out = model(ids, positions, metadata)
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

        SlidingWindowFlexInnerAttention.window = window
        self.addCleanup(delattr, SlidingWindowFlexInnerAttention, "window")
        with mock.patch.object(
            FlexInnerAttention, "forward", _dense_attention(positions)
        ):
            out = model(ids, positions, metadata)
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

        torch.nn.functional.cross_entropy(ref, labels).backward()
        torch.nn.functional.cross_entropy(out, labels).backward()
        hf_grads = adapter.to_hf(
            adapter.from_hf(
                {
                    n: torch.zeros_like(p) if p.grad is None else p.grad
                    for n, p in hf.named_parameters()
                }
                | ({"lm_head.weight": hf.lm_head.weight.grad} if not tie else {})
            )
        )
        grads = adapter.to_hf({n: p.grad for n, p in model.named_parameters()})
        self.assertEqual(sorted(grads), sorted(hf_grads))
        for name, value in hf_grads.items():
            torch.testing.assert_close(
                grads[name], value, rtol=1e-4, atol=1e-5, msg=name
            )

    def test_released_settings(self):
        self._run()

    def test_packed_documents(self):
        self._run(positions=torch.cat([torch.arange(17), torch.arange(23)]))

    def test_dense_prefix_layers_rotate(self):
        self._run(first_k_dense=2)

    def test_untied_with_attention_bias(self):
        self._run(tie=False, bias=True)

    def test_softmax_and_sum(self):
        self._run(selection="softmax", combination="sum")

    def test_unnormalized_sigmoid_without_shared_experts(self):
        self._run(norm_topk=False, shared=0)

    def test_rms_norm(self):
        self._run(rms_norm_eps=1e-5)


if __name__ == "__main__":
    unittest.main()
