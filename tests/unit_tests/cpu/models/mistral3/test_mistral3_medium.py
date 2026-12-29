# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mistral Medium 3.5 (Ministral3 text + Pixtral) vs a tiny random HF model, and
the FP8 load."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.gemma4.model import (
    Gemma4GateUpLinear,
    Gemma4QKVLinear,
    Gemma4SDPAInnerAttention,
)
from torchtitan.models.mistral3 import build_model_config, Mistral3Model
from torchtitan.models.mistral3.model import Mistral3SiluGLU
from torchtitan.models.mistral3.multimodal import (
    build_multimodal_config,
    Mistral3MultimodalModel,
)
from torchtitan.models.mistral4.model import Mistral4RoPE
from transformers import (
    Mistral3Config,
    Mistral3ForConditionalGeneration,
    PixtralVisionConfig,
)

SEQ, VOCAB, IMAGE_ID = 48, 128, 10


def _sdpa(config):
    """FlexAttention has no CPU backward: gradients go through SDPA here."""
    for layer in config.layers:
        layer.attention.inner_attention = Gemma4SDPAInnerAttention.Config()
    return config
TEXT = dict(
    model_type="ministral3",
    vocab_size=VOCAB,
    hidden_size=80,
    intermediate_size=96,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    hidden_act="silu",
    rms_norm_eps=1e-5,
    max_position_embeddings=SEQ,
    initializer_range=0.02,
    pad_token_id=11,
    tie_word_embeddings=False,
    sliding_window=None,
    # YaRN with a short original context, so that it takes effect.
    rope_parameters=dict(
        rope_type="yarn",
        rope_theta=1e4,
        factor=4.0,
        original_max_position_embeddings=12,
        beta_fast=4.0,
        beta_slow=1.0,
        mscale=1.0,
        mscale_all_dim=0.0,
        llama_4_scaling_beta=0,
    ),
)
VISION = dict(
    model_type="pixtral",
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=2,
    num_attention_heads=2,
    head_dim=16,
    hidden_act="silu",
    image_size=56,
    patch_size=14,
    num_channels=3,
    rope_parameters=dict(rope_theta=10000.0, rope_type="axial"),
)


class TestMistralMedium(unittest.TestCase):
    flavor = "medium3_5_128B"
    text = TEXT

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        torch.manual_seed(0)
        config = Mistral3Config(
            text_config=dict(self.text),
            vision_config=PixtralVisionConfig(**VISION),
            image_token_index=IMAGE_ID,
            multimodal_projector_bias=False,
            projector_hidden_act="gelu",
            spatial_merge_size=2,
            vision_feature_layer=-1,
            tie_word_embeddings=False,
        )
        config._attn_implementation = "sdpa"
        self.hf = Mistral3ForConditionalGeneration(config).train()
        with torch.no_grad():
            for name, p in self.hf.named_parameters():
                if "norm" in name or "ln_pre" in name:
                    p.uniform_(0.5, 1.5)
        (self.path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "mistral3",
                    "text_config": self.text,
                    "vision_config": VISION,
                    "image_token_index": IMAGE_ID,
                    "projector_hidden_act": "gelu",
                    "spatial_merge_size": 2,
                    "vision_feature_layer": -1,
                }
            )
        )

    def _release_state(self):
        """The HF weights under the Medium 3.5 release's names."""
        return {
            k: v.detach().clone().contiguous()
            for k, v in self.hf.state_dict().items()
        }

    _q_key = "model.language_model.layers.0.self_attn.q_proj.weight"

    def _write_index(self, state):
        save_file(state, self.path / "model-00001-of-00001.safetensors")
        index = {"weight_map": {k: "model-00001-of-00001.safetensors" for k in state}}
        (self.path / "model.safetensors.index.json").write_text(json.dumps(index))

    def _build(self, config, cls, state):
        adapter = cls.state_dict_adapter_cls(config, str(self.path))
        model = config.build()
        model.init_states()
        params = dict(model.named_parameters())
        converted = adapter.from_hf(dict(state))
        self.assertEqual(set(params), set(converted) - ({"lm_head.weight"} - set(params)))
        model.load_state_dict(converted, strict=False)
        return model.train(), adapter

    def _compare(self, ours_out, ref, model, adapter):
        torch.testing.assert_close(ours_out, ref, rtol=1e-4, atol=1e-5)
        labels = torch.randint(0, VOCAB, (ref.shape[0],))
        torch.nn.functional.cross_entropy(ref, labels).backward()
        torch.nn.functional.cross_entropy(ours_out, labels).backward()
        grads = adapter.from_hf(
            {
                n: (torch.zeros_like(p) if p.grad is None else p.grad)
                for n, p in self.hf.named_parameters()
            }
        )
        for name, p in model.named_parameters():
            torch.testing.assert_close(
                p.grad, grads[name], rtol=1e-3, atol=1e-6, msg=name
            )

    def test_yarn_layers_follow_hf_ops(self):
        config = build_model_config(
            self.flavor,
            parallelism=ParallelismConfig(),
            hf_assets_path=str(self.path),
        )
        layer = config.layers[0]
        # Three projections and two FFN matmuls, not fused ones; SiLU as HF.
        self.assertIsInstance(layer.attention.qkv_linear, Gemma4QKVLinear.Config)
        self.assertIsInstance(layer.feed_forward.w13, Gemma4GateUpLinear.Config)
        self.assertIsInstance(layer.feed_forward.activation_fn, Mistral3SiluGLU.Config)
        self.assertIsInstance(layer.attention.rope, Mistral4RoPE.Config)
        self.assertFalse(layer.attention.rope.interleave)
        self.assertEqual(config.tok_embeddings.padding_idx, 11)

    def test_rope_matches_hf_yarn(self):
        config = build_model_config(
            self.flavor,
            parallelism=ParallelismConfig(),
            hf_assets_path=str(self.path),
        )
        rope = config.layers[0].attention.rope.build()
        rope.init_states()
        rotary = self.hf.model.language_model.rotary_emb
        positions = torch.arange(SEQ)
        cos, sin = rotary(torch.zeros(1, 1, 1), positions[None])
        torch.testing.assert_close(
            rope.cache[positions], torch.cat([cos[0, :, :8], sin[0, :, :8]], -1)
        )
        # The llama-4 query scale steps up past the original context length.
        query, key = torch.ones(SEQ, 1, 16), torch.ones(SEQ, 1, 16)
        q_out, k_out = rope(query, key, positions)
        beta = self.text["rope_parameters"]["llama_4_scaling_beta"]
        scale = 1 + beta * torch.log(1 + torch.floor(positions / 12))
        torch.testing.assert_close(q_out, k_out * scale[:, None, None])

    def test_text_logits_grads_and_round_trip(self):
        state = self._release_state()
        self._write_index(state)
        text = {
            k: v
            for k, v in state.items()
            if "vision_tower" not in k and "multi_modal" not in k
        }
        for backend in ("flex", "sdpa"):
            with self.subTest(backend):
                self.hf.zero_grad()
                config = build_model_config(
                    self.flavor,
                    parallelism=ParallelismConfig(),
                    attn_backend="flex",
                    hf_assets_path=str(self.path),
                )
                if backend == "sdpa":
                    config = _sdpa(config)
                model, adapter = self._build(config, Mistral3Model, text)
                ids = torch.randint(12, VOCAB, (SEQ,))
                positions = torch.arange(SEQ)
                with torch.set_grad_enabled(backend == "sdpa"):
                    metadata = model._get_attention_metadata(positions)
                    out = model(ids, positions, metadata)
                ref = self.hf(input_ids=ids[None], use_cache=False).logits[0]
                if backend == "sdpa":
                    self._compare(out, ref, model, adapter)
                else:  # flex has no backward on CPU
                    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
                back = adapter.to_hf(dict(model.state_dict()))
                self.assertEqual(set(back), set(text))
                for name, value in text.items():
                    torch.testing.assert_close(back[name], value, rtol=0, atol=0)
                # An export copies the vision weights of the source checkpoint.
                out = adapter.to_hf_export(dict(model.state_dict()))
                self.assertEqual(set(out), set(state))

    def test_images_logits_grads_and_round_trip(self):
        state = self._release_state()
        self._write_index(state)
        config = _sdpa(
            build_multimodal_config(
                self.flavor, hf_assets_path=str(self.path)
            )
        )
        model, adapter = self._build(config, Mistral3MultimodalModel, state)
        # Two images of different sizes: 4x4 and 2x4 patches, merged 2x2.
        image_sizes = torch.tensor([[56, 56], [28, 56]])
        pixels = torch.randn(2, 3, 56, 56)
        ids = torch.randint(12, VOCAB, (SEQ,))
        ids[3:7] = IMAGE_ID
        ids[20:22] = IMAGE_ID
        positions = torch.arange(SEQ)
        out = model(ids, positions, pixel_values=pixels, image_sizes=image_sizes)
        ref = self.hf(
            input_ids=ids[None],
            pixel_values=pixels,
            image_sizes=image_sizes,
            use_cache=False,
        ).logits[0]
        self._compare(out, ref, model, adapter)
        back = adapter.to_hf(dict(model.state_dict()))
        self.assertEqual(set(back), set(state))
        for name, value in state.items():
            torch.testing.assert_close(back[name], value, rtol=0, atol=0)

    def test_fp8_storage_reader_dequantizes(self):
        key = self._q_key
        raw = torch.randn(4, 4).to(torch.float8_e4m3fn)
        scale = torch.tensor(0.5, dtype=torch.bfloat16)
        state = {key: raw, key + "_scale_inv": scale}
        self._write_index(state)
        adapter = Mistral3Model.state_dict_adapter_cls(
            build_model_config(
                self.flavor,
                parallelism=ParallelismConfig(),
                hf_assets_path=str(self.path),
            ),
            str(self.path),
        )
        destination = {key: torch.zeros(4, 4, dtype=torch.bfloat16)}
        torch.distributed.checkpoint.load(
            destination, storage_reader=adapter.get_hf_storage_reader(str(self.path))
        )
        expected = (raw.float() * 0.5).to(torch.bfloat16)
        torch.testing.assert_close(destination[key], expected, rtol=0, atol=0)
        native = adapter.from_hf(state)
        torch.testing.assert_close(
            native["layers.0.attention.qkv_linear.wq.weight"],
            raw.float() * 0.5,
            rtol=0,
            atol=0,
        )


class TestDevstral2(TestMistralMedium):
    """Devstral Small 2: llama-4 query scaling, both mscales, no pad_token_id, and
    the ``language_model.`` key layout."""

    flavor = "devstral2_small_24B"
    text = {
        **{k: v for k, v in TEXT.items() if k != "pad_token_id"},
        "rope_parameters": dict(
            TEXT["rope_parameters"],
            beta_fast=32.0,
            llama_4_scaling_beta=0.1,
            mscale_all_dim=1.0,
        ),
    }
    _q_key = "language_model.model.layers.0.self_attn.q_proj.weight"

    def _release_state(self):
        state = {}
        for key, value in super()._release_state().items():
            key = key.removeprefix("model.")
            if key.startswith("language_model."):
                key = "language_model.model." + key.removeprefix("language_model.")
            elif key == "lm_head.weight":
                key = "language_model.lm_head.weight"
            state[key] = value
        return state


if __name__ == "__main__":
    unittest.main()
