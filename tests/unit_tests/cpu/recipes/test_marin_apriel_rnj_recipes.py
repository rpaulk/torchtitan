# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The recipes of ``MARIN_APRIEL_RNJ_RECIPES.md``.

The token id test needs the released tokenizers: set e.g.
``RNJ1_5_8B_HF_ASSETS_PATH``.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import grain.python as grain
import numpy as np
import torch

from torchtitan.components.data.types import DatasetBuildContext
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan_recipes.models import apriel, common, local_data, marin, rnj1
from transformers import AutoTokenizer

_KINDS = ("pretrain", "cpt", "sft", "lora")

# The model fields of the released config.json files, at a few layers.
_BASE = dict(
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    hidden_size=4096,
    vocab_size=128256,
    initializer_range=0.02,
)
_MARIN_8B = dict(
    _BASE,
    model_type="llama",
    hidden_act="silu",
    intermediate_size=14336,
    num_hidden_layers=32,
    max_position_embeddings=4096,
    rms_norm_eps=1e-5,
    rope_theta=500000,
    rope_scaling=dict(
        rope_type="llama3",
        factor=8.0,
        low_freq_factor=1.0,
        high_freq_factor=4.0,
        original_max_position_embeddings=8192,
    ),
)
_MARIN_32B = dict(
    _MARIN_8B,
    model_type="qwen3",
    hidden_size=5120,
    intermediate_size=27648,
    num_hidden_layers=64,
    num_attention_heads=40,
)
_YARN = dict(
    rope_type="yarn",
    rope_theta=10000,
    factor=20.0,
    original_max_position_embeddings=8192,
    attention_factor=1.0,
)
_GEMMA = dict(
    _BASE,
    model_type="gemma3_text",
    hidden_activation="gelu_pytorch_tanh",
    intermediate_size=16384,
    num_hidden_layers=32,
    query_pre_attn_scalar=128,
    rms_norm_eps=1e-6,
    rope_theta=10000,
    final_logit_softcapping=30.0,
)
_RNJ1 = dict(
    _GEMMA,
    max_position_embeddings=32768,
    sliding_window=32768,
    sliding_window_pattern=1,
    rope_scaling=_YARN,
)
_PATTERN = "LLLGLLLGLLLGLGGGGGLGLLLGLLLGLLLL"
_RNJ1_5 = dict(
    _GEMMA,
    max_position_embeddings=163840,
    sliding_window=8192,
    layer_types=[
        "chunked_attention" if c == "L" else "full_attention" for c in _PATTERN
    ],
    rope_parameters=dict(full_attention=_YARN, chunked_attention=_YARN),
)
_APRIEL = dict(
    model_type="llava",
    text_config=dict(
        _BASE,
        hidden_act="silu",
        hidden_size=5120,
        intermediate_size=14336,
        num_hidden_layers=48,
        max_position_embeddings=262400,
        rope_theta=1e9,
        rms_norm_eps=1e-5,
        vocab_size=131072,
    ),
)
# module, recipe prefix, config.json, layers, kinds
_MODELS = (
    (marin, "marin_8b", _MARIN_8B, 32, _KINDS),
    (marin, "marin_8b_instruct", _MARIN_8B, 32, ("sft", "lora")),
    (marin, "marin_32b", _MARIN_32B, 64, _KINDS),
    (rnj1, "rnj1_8b", _RNJ1, 32, _KINDS),
    (rnj1, "rnj1_5_8b", _RNJ1_5, 32, _KINDS),
    (apriel, "apriel_1_6_15b", _APRIEL, 48, _KINDS),
)


class TestRecipes(unittest.TestCase):
    def setUp(self):
        # The defaults, whatever the caller's environment holds.
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop(local_data.TRAIN_FILE_ENV, None)
        os.environ.pop(local_data.HELDOUT_FILE_ENV, None)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _recipe(self, module, prefix, hf_config, kind):
        assets = self.tmp / prefix
        assets.mkdir(exist_ok=True)
        (assets / "config.json").write_text(json.dumps(hf_config))
        return getattr(module, f"{prefix}_{kind}")(str(assets))

    def test_every_recipe_config(self):
        for module, prefix, hf_config, n_layers, kinds in _MODELS:
            for kind in kinds:
                with self.subTest(name=prefix, kind=kind):
                    config = self._recipe(module, prefix, hf_config, kind)
                    config.to_dict()
                    self.assertEqual(len(config.model.layers), n_layers)
                    for layer in config.model.layers:
                        inner = layer.attention.inner_attention
                        self.assertIn("Flex", type(inner).__qualname__)
                    checkpointer = config.checkpointer
                    self.assertEqual(
                        checkpointer.initial_load_in_hf, kind != "pretrain"
                    )
                    self.assertEqual(checkpointer.last_save_in_hf, kind != "lora")
                    self.assertEqual(
                        config.validator is not None, kind in ("sft", "lora")
                    )

    def test_rnj15_layer_pattern(self):
        config = self._recipe(rnj1, "rnj1_5_8b", _RNJ1_5, "cpt")
        inner = [layer.attention.inner_attention for layer in config.model.layers]
        pattern = "".join("G" if i.is_full_attention else "L" for i in inner)
        self.assertEqual(pattern, _PATTERN)
        self.assertEqual(
            {i.chunk_size for i in inner if not i.is_full_attention}, {4096}
        )

    def test_lora_trains_only_adapters(self):
        for module, prefix, hf_config, n_layers, _ in _MODELS:
            with self.subTest(name=prefix):
                config = self._recipe(module, prefix, hf_config, "lora")
                with torch.device("meta"):
                    model = config.model.build()
                trainable = [k for k, p in model.named_parameters() if p.requires_grad]
                # A and B of each target in every layer.
                self.assertEqual(len(trainable), 2 * 4 * n_layers)
                self.assertTrue(all(".lora_" in k for k in trainable))

    def test_chat_token_ids(self):
        """Only the answer is trained on, and the prompt is a prefix of the sample."""
        row = dict(instruction="What is 2+2?", context="", response="It is 4.")
        ran = 0
        for module, prefix, hf_config, _, _ in _MODELS:
            assets = os.environ.get(f"{prefix.upper()}_HF_ASSETS_PATH")
            if assets is None:
                continue
            ran += 1
            with self.subTest(name=prefix):
                config = self._recipe(module, prefix, hf_config, "sft")
                processor_config = config.dataloader.dataset.dataset.processor
                tokenizer = HuggingFaceTokenizer(tokenizer_path=assets)
                processor = processor_config.build(
                    context=DatasetBuildContext(
                        tokenizer=tokenizer,
                        max_context_length=4096,
                        num_tokens_per_microbatch=4096,
                        read_options=grain.ReadOptions(),
                    )
                )
                sample = processor(row, np.random.default_rng(0))

                hf = AutoTokenizer.from_pretrained(assets)
                if processor_config.chat_template_path is not None:
                    path = Path(processor_config.chat_template_path)
                    hf.chat_template = path.read_text()
                messages = common.dolly_messages(row)
                kwargs = {"tokenize": True, "return_dict": False}
                full = hf.apply_chat_template(messages, **kwargs)
                prompt = hf.apply_chat_template(
                    messages[:1], add_generation_prompt=True, **kwargs
                )
                end = hf.convert_tokens_to_ids(processor_config.end_of_turn_token)
                # Templates may end with a newline, which training drops.
                full = full[: len(full) - full[::-1].index(end)]
                self.assertEqual(list(sample.input_ids), full[:-1])
                # Only the tokens after the prompt are trained on.
                n_masked = len(prompt) - 1
                self.assertEqual(
                    list(sample.labels[:n_masked]), [IGNORE_INDEX] * n_masked
                )
                self.assertEqual(list(sample.labels[n_masked:]), full[len(prompt) :])
        if not ran:
            self.skipTest("no released tokenizers given")


if __name__ == "__main__":
    unittest.main()
