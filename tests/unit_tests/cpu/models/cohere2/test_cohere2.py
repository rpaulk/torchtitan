# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Cohere2: tiny random HF models vs ours, and the adapter round trip.

The released repo is gated, so ``configs/c4ai-command-r7b-12-2024/config.json``
was copied from the public re-upload mlx-community/c4ai-command-r7b-12-2024-bf16.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.cohere2 import build_model_config, Cohere2Model
from torchtitan.models.cohere2.flavors import FULL, make_model_config, SLIDING
from torchtitan.models.cohere2.model import Cohere2RoPE
from torchtitan.models.common.attention import (
    FlexInnerAttention,
    SlidingWindowFlexInnerAttention,
)
from transformers import Cohere2Config, Cohere2ForCausalLM

CONFIG_DIR = Path(__file__).parent / "configs" / "c4ai-command-r7b-12-2024"
# The official repo's safetensors parameter count, from the Hub's public metadata.
R7B_PARAMETERS = 8_028_033_024


def _released() -> dict:
    return json.loads((CONFIG_DIR / "config.json").read_text())


def _build(hf: dict, **kwargs):
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "config.json").write_text(json.dumps(hf))
        return build_model_config(
            "7B", parallelism=ParallelismConfig(), hf_assets_path=tmp, **kwargs
        )


class TestCohere2Config(unittest.TestCase):
    def test_released_flavor(self):
        cfg = _build(_released())
        self.assertEqual(len(cfg.layers), 32)
        attn = cfg.layers[0].attention
        self.assertEqual((attn.n_heads, attn.n_kv_heads), (32, 8))
        self.assertEqual((cfg.dim, cfg.vocab_size), (4096, 256000))
        self.assertEqual(cfg.max_context_length, 8192)
        self.assertEqual(cfg.lm_head.logit_scale, 0.25)
        self.assertTrue(cfg.enable_weight_tying)
        sliding = [layer.attention.rope is not None for layer in cfg.layers]
        self.assertEqual(sliding, [True, True, True, False] * 8)
        self.assertEqual(attn.inner_attention.sliding_window_size, 4096)
        self.assertEqual(attn.rope.theta, 50000)

    def test_layer_types_match_transformers(self):
        hf = _released()
        for pattern, n in ((4, 32), (3, 7), (1, 2)):
            hf.update(sliding_window_pattern=pattern, num_hidden_layers=n)
            expected = Cohere2Config.from_dict(dict(hf)).layer_types
            got = [
                SLIDING if layer.attention.rope is not None else FULL
                for layer in _build(hf).layers
            ]
            self.assertEqual(got, expected)

    def test_parameter_count_matches_release(self):
        with torch.device("meta"):
            model = _build(_released()).build()
        self.assertEqual(sum(p.numel() for p in model.parameters()), R7B_PARAMETERS)

    def test_transformers5_saved_config(self):
        released = _released()
        saved = Cohere2Config.from_dict(dict(released)).to_dict()
        self.assertIn("rope_parameters", saved)
        a, b = _build(released), _build(saved)
        self.assertEqual(
            [layer.attention.rope for layer in a.layers],
            [layer.attention.rope for layer in b.layers],
        )
        self.assertEqual(a.enable_weight_tying, b.enable_weight_tying)

    def test_seq_len_may_exceed_config(self):
        self.assertEqual(_build(_released(), seq_len=9000).max_context_length, 9000)

    def test_unsupported_settings_raise(self):
        for change in (
            {"hidden_act": "gelu"},
            {"attention_dropout": 0.1},
            {"rope_scaling": {"rope_type": "yarn", "factor": 2.0}},
        ):
            with self.subTest(change=change):
                with self.assertRaises(NotImplementedError):
                    _build({**_released(), **change})
        with self.assertRaisesRegex(ValueError, "hf_assets_path"):
            build_model_config("7B", parallelism=ParallelismConfig())

    def test_rope_rounds_to_query_dtype_as_hf(self):
        rope = Cohere2RoPE.Config(dim=16, max_context_length=64, theta=50000).build()
        hf = Cohere2ForCausalLM(
            Cohere2Config(
                vocab_size=8,
                hidden_size=64,
                intermediate_size=8,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                rope_parameters={"rope_type": "default", "rope_theta": 50000},
            )
        ).model.rotary_emb
        torch.manual_seed(0)
        q = torch.randn(64, 4, 16).bfloat16()
        positions = torch.arange(64)
        cos, sin = hf(q, positions[None])
        cos, sin = cos[0, :, None].float(), sin[0, :, None].float()
        x = q.float()
        rotated = torch.stack([-x[..., 1::2], x[..., ::2]], -1).flatten(-2)
        expected = (x * cos + rotated * sin).bfloat16()
        # The compiled and eager rotations may differ by one bf16 ulp.
        torch.testing.assert_close(
            rope(q, None, positions).float(), expected.float(), rtol=1 / 128, atol=0
        )


def _dense_attention(positions: torch.Tensor):
    """Stands in for flex_attention, which has no backward on CPU."""
    document = (positions == 0).cumsum(0)
    index = torch.arange(len(positions))
    causal = (document[:, None] == document[None]) & (index[:, None] >= index[None])

    def forward(self, q, k, v, *, attention_metadata, scale=None, enable_gqa=False):
        mask = causal
        if isinstance(self, SlidingWindowFlexInnerAttention):
            mask = mask & (index[:, None] - index[None] < self.window)
        out = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1)[None],
            k.transpose(0, 1)[None],
            v.transpose(0, 1)[None],
            attn_mask=mask,
            scale=scale,
            enable_gqa=enable_gqa,
        )
        return out[0].transpose(0, 1)

    return forward


class TestCohere2AgainstHF(unittest.TestCase):
    def _run(self, *, tie: bool, bias: bool, positions: torch.Tensor, pattern: int = 3):
        torch.manual_seed(0)
        seq, vocab, window = len(positions), 128, 7
        config = Cohere2Config(
            vocab_size=vocab,
            hidden_size=64,
            intermediate_size=96,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            logit_scale=0.25,
            layer_norm_eps=1e-5,
            max_position_embeddings=seq,
            sliding_window=window,
            layer_types=[SLIDING if (i + 1) % pattern else FULL for i in range(4)],
            pad_token_id=0,
            eos_token_id=2,
            bos_token_id=1,
            attention_bias=bias,
            tie_word_embeddings=tie,
            rope_parameters={"rope_type": "default", "rope_theta": 50000},
            attn_implementation="sdpa",
            dtype=torch.float32,
        )
        hf = Cohere2ForCausalLM(config).float().eval()
        # Ones-initialized norms and zero biases would hide mapping mistakes.
        with torch.no_grad():
            for name, p in hf.named_parameters():
                if "norm" in name:
                    p.uniform_(0.5, 1.5)
                if name.endswith("bias"):
                    p.normal_(std=0.1)

        cfg = make_model_config(
            "flex",
            seq_len=seq,
            parallelism=ParallelismConfig(),
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            hidden_dim=96,
            vocab_size=vocab,
            layer_types=config.layer_types,
            sliding_window=window,
            theta=50000,
            logit_scale=0.25,
            attention_bias=bias,
            tie_word_embeddings=tie,
        )
        adapter = Cohere2Model.state_dict_adapter_cls(cfg, None)
        model = cfg.build()
        model.init_states()
        state = adapter.from_hf(dict(hf.state_dict()))
        missing, unexpected = model.load_state_dict(state, strict=False)
        self.assertEqual(unexpected, [])
        self.assertEqual(
            [n for n in missing if n in dict(model.named_parameters())], []
        )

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
        hf_grads = {n: p.grad for n, p in hf.named_parameters()}
        grads = {n: p.grad for n, p in model.named_parameters()}
        grads = adapter.to_hf(grads)
        self.assertEqual(sorted(grads), sorted(hf_grads))
        for name, value in hf_grads.items():
            torch.testing.assert_close(
                grads[name], value, rtol=1e-4, atol=1e-5, msg=name
            )

        back = adapter.to_hf(dict(model.state_dict()))
        expected = hf.state_dict()
        if tie:
            del expected["lm_head.weight"]
        self.assertEqual(sorted(back), sorted(expected))
        for name, value in expected.items():
            torch.testing.assert_close(back[name], value, rtol=0, atol=0)

    def test_tied(self):
        self._run(tie=True, bias=False, positions=torch.arange(40))

    def test_untied_with_attention_bias(self):
        self._run(tie=False, bias=True, positions=torch.arange(40))

    def test_packed_documents(self):
        positions = torch.cat([torch.arange(17), torch.arange(23)])
        self._run(tie=True, bias=False, positions=positions)


if __name__ == "__main__":
    unittest.main()
