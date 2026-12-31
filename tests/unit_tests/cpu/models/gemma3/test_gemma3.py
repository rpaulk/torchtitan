# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma 3 (text and images) vs a tiny random HF model, and the adapters."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.gemma3 import build_model_config, Gemma3Model
from torchtitan.models.gemma3.multimodal import (
    build_multimodal_config,
    Gemma3MultimodalModel,
)
from transformers import Gemma3Config, Gemma3ForConditionalGeneration

VOCAB, IMAGE_ID, PER_IMAGE = 300, 290, 4
# As the released config.json: rope_scaling, and no rope thetas or layer types.
TEXT = dict(
    model_type="gemma3_text",
    vocab_size=VOCAB,
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=6,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    query_pre_attn_scalar=24,
    sliding_window=12,
    max_position_embeddings=4096,
    rope_scaling={"rope_type": "linear", "factor": 8.0},
)
VISION = dict(
    model_type="siglip_vision_model",
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=2,
    num_attention_heads=2,
    image_size=56,
    patch_size=14,
    vision_use_head=False,
)
SEQ = 48  # past the sliding window


class TestGemma3(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # A compiled FlexAttention kernel left behind breaks inductor's CPU
        # compile of a later sliding-window kernel (Phi-4, SmolLM3 tests).
        self.addCleanup(torch._dynamo.reset)
        self.path = Path(tmp.name)
        torch.manual_seed(0)
        config = Gemma3Config(
            text_config=dict(TEXT, _sliding_window_pattern=6),
            vision_config=dict(VISION),
            mm_tokens_per_image=PER_IMAGE,
            image_token_index=IMAGE_ID,
        )
        config._attn_implementation = "sdpa"
        self.hf = Gemma3ForConditionalGeneration(config).train()
        with torch.no_grad():
            for name, p in self.hf.named_parameters():
                if "norm" in name and "vision" not in name:
                    p.uniform_(-0.5, 0.5)
                if name.endswith("mm_input_projection_weight"):
                    p.normal_(std=0.02)
        (self.path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "gemma3",
                    "text_config": TEXT,
                    "vision_config": VISION,
                    "mm_tokens_per_image": PER_IMAGE,
                    "image_token_index": IMAGE_ID,
                }
            )
        )

    def _release_state(self):
        """The HF weights under the release's names (no tied lm_head)."""
        state = {}
        for k, v in self.hf.state_dict().items():
            if k == "lm_head.weight":
                continue
            k = k.removeprefix("model.")
            if k.startswith("language_model."):
                k = "language_model.model." + k.removeprefix("language_model.")
            if k.startswith("vision_tower.") and "vision_model." not in k:
                k = "vision_tower.vision_model." + k.removeprefix("vision_tower.")
            state[k] = v.detach().clone().contiguous()
        save_file(state, self.path / "model-00001-of-00001.safetensors")
        index = {"weight_map": {k: "model-00001-of-00001.safetensors" for k in state}}
        (self.path / "model.safetensors.index.json").write_text(json.dumps(index))
        return state

    def _build(self, config, cls, state):
        adapter = cls.state_dict_adapter_cls(config, str(self.path))
        model = config.build()
        model.init_states()
        converted = adapter.from_hf(dict(state))
        names = {n for n, _ in model.named_parameters()}
        self.assertEqual(names, set(converted) - ({"lm_head.weight"} - names))
        model.load_state_dict(converted, strict=False)
        return model.train(), adapter

    def _compare(self, out, ref, model, adapter):
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
        labels = torch.randint(0, VOCAB, (ref.shape[0],))
        torch.nn.functional.cross_entropy(ref, labels).backward()
        torch.nn.functional.cross_entropy(out, labels).backward()
        grads = adapter.from_hf(
            {
                n: (torch.zeros_like(p) if p.grad is None else p.grad)
                for n, p in self.hf.named_parameters()
                if n != "lm_head.weight"
            }
        )
        for name, p in model.named_parameters():
            torch.testing.assert_close(
                p.grad, grads[name], rtol=1e-3, atol=1e-6, msg=name
            )

    def test_config_is_read_from_checkpoint(self):
        config = build_model_config(
            "27b", parallelism=ParallelismConfig(), hf_assets_path=str(self.path)
        )
        sliding, full = config.layers[0].attention, config.layers[5].attention
        self.assertEqual((sliding.rope.theta, sliding.rope.factor), (1e4, 1.0))
        self.assertEqual((full.rope.theta, full.rope.factor), (1e6, 8.0))
        self.assertEqual(full.query_pre_attn_scalar, 24)
        self.assertEqual(sliding.inner_attention.sliding_window_size, 12)
        self.assertTrue(config.enable_weight_tying)

    def test_text_logits_grads_and_round_trip(self):
        state = self._release_state()
        text = {k: v for k, v in state.items() if k.startswith("language_model.")}
        for backend in ("flex", "sdpa"):
            with self.subTest(backend):
                self.hf.zero_grad()
                config = build_model_config(
                    "27b",
                    parallelism=ParallelismConfig(),
                    seq_len=SEQ,
                    attn_backend=backend,
                    hf_assets_path=str(self.path),
                )
                model, adapter = self._build(config, Gemma3Model, text)
                ids = torch.randint(1, 200, (SEQ,))
                positions = torch.arange(SEQ)
                with torch.set_grad_enabled(backend == "sdpa"):
                    out = model(ids, positions)
                ref = self.hf(input_ids=ids[None], use_cache=False).logits[0]
                if backend == "sdpa":
                    self._compare(out, ref, model, adapter)
                else:  # flex has no backward on CPU
                    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
                back = adapter.to_hf(dict(model.state_dict()))
                self.assertEqual(set(back), set(text))
                for name, value in text.items():
                    torch.testing.assert_close(back[name], value, rtol=0, atol=0)
                exported = adapter.to_hf_export(dict(model.state_dict()))
                self.assertEqual(set(exported), set(state))

    def test_images_logits_grads_and_round_trip(self):
        state = self._release_state()
        config = build_multimodal_config(
            "27b", hf_assets_path=str(self.path), seq_len=SEQ
        )
        model, adapter = self._build(config, Gemma3MultimodalModel, state)
        pixels = torch.randn(2, 3, 56, 56)
        ids = torch.randint(1, 200, (SEQ,))
        ids[3 : 3 + PER_IMAGE] = IMAGE_ID
        ids[20 : 20 + PER_IMAGE] = IMAGE_ID
        types = (ids == IMAGE_ID).long()
        out = model(ids, torch.arange(SEQ), pixel_values=pixels)
        ref = self.hf(
            input_ids=ids[None],
            pixel_values=pixels,
            token_type_ids=types[None],
            use_cache=False,
        ).logits[0]
        self._compare(out, ref, model, adapter)
        back = adapter.to_hf(dict(model.state_dict()))
        self.assertEqual(set(back), set(state))
        for name, value in state.items():
            torch.testing.assert_close(back[name], value, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
