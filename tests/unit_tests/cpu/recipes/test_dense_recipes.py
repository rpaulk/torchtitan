# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The recipes of ``DENSE_RECIPES.md`` and the example records.

The token id test needs the released tokenizers: set e.g.
``PHI4_14B_HF_ASSETS_PATH``.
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
from torchtitan_recipes.models import (
    common,
    granite4,
    local_data,
    mistral_small3,
    phi4,
    smollm3,
)

_EXAMPLES = Path(common.__file__).parent / "examples"
_KINDS = ("pretrain", "cpt", "sft", "lora")

# The model fields of the released config.json files.
_LLAMA = dict(
    hidden_act="silu",
    attention_bias=False,
    mlp_bias=False,
    attention_dropout=0.0,
)
_PHI4 = dict(
    **_LLAMA,
    hidden_size=5120,
    intermediate_size=17920,
    num_hidden_layers=40,
    num_attention_heads=40,
    num_key_value_heads=10,
    max_position_embeddings=16384,
    rope_theta=250000,
    rms_norm_eps=1e-5,
    initializer_range=0.02,
    pad_token_id=100349,
    tie_word_embeddings=False,
    vocab_size=100352,
)
_SMOLLM3 = dict(
    **_LLAMA,
    hidden_size=2048,
    intermediate_size=11008,
    num_hidden_layers=36,
    num_attention_heads=16,
    num_key_value_heads=4,
    max_position_embeddings=65536,
    no_rope_layer_interval=4,
    rope_theta=5000000.0,
    rms_norm_eps=1e-6,
    initializer_range=0.02,
    pad_token_id=128004,
    tie_word_embeddings=True,
    vocab_size=128256,
)
_GRANITE = dict(
    **_LLAMA,
    model_type="granite",
    hidden_size=2560,
    intermediate_size=8192,
    num_hidden_layers=40,
    num_attention_heads=40,
    num_key_value_heads=8,
    max_position_embeddings=131072,
    rope_theta=10000000,
    rms_norm_eps=1e-5,
    initializer_range=0.1,
    attention_multiplier=0.015625,
    embedding_multiplier=1.0,
    residual_multiplier=1.0,
    logits_scaling=1.0,
    pad_token_id=100257,
    tie_word_embeddings=False,
    vocab_size=100352,
)
_MISTRAL = dict(
    model_type="mistral3",
    text_config=dict(
        hidden_act="silu",
        head_dim=128,
        hidden_size=5120,
        intermediate_size=32768,
        num_hidden_layers=40,
        num_attention_heads=32,
        num_key_value_heads=8,
        max_position_embeddings=131072,
        rope_theta=1e9,
        rms_norm_eps=1e-5,
        initializer_range=0.02,
        vocab_size=131072,
    ),
)
_MODELS = (
    (mistral_small3, _MISTRAL, 40),
    (smollm3, _SMOLLM3, 36),
    (phi4, _PHI4, 40),
    (granite4, _GRANITE, 40),
)


def _records(name: str) -> list[dict]:
    lines = (_EXAMPLES / name).read_text().splitlines()
    return [json.loads(line) for line in lines]


class TestDenseRecipes(unittest.TestCase):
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

    def _recipe(self, module, hf_config, kind):
        assets = self.tmp / module.SPEC.name
        assets.mkdir(exist_ok=True)
        (assets / "config.json").write_text(json.dumps(hf_config))
        return getattr(module, f"{module.SPEC.name}_{kind}")(str(assets))

    def test_every_recipe_config(self):
        for module, hf_config, n_layers in _MODELS:
            for kind in _KINDS:
                with self.subTest(name=module.SPEC.name, kind=kind):
                    config = self._recipe(module, hf_config, kind)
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
                    chat = kind in ("sft", "lora")
                    self.assertEqual(config.validator is not None, chat)
                    if chat:
                        for loader in (config.dataloader, config.validator.dataloader):
                            self.assertIsInstance(
                                loader.dataset.dataset.processor,
                                local_data.ReleasedChatProcessor.Config,
                            )

    def test_mistral_continued_pretraining_uses_a_lower_lr(self):
        expected = {"cpt": 1e-6, "pretrain": 3e-4}
        for kind, lr in expected.items():
            config = self._recipe(mistral_small3, _MISTRAL, kind)
            self.assertEqual([o.lr for o in config.optim.optimizer.optimizers], [lr])

    def test_local_files_replace_the_public_datasets(self):
        os.environ[local_data.TRAIN_FILE_ENV] = "train.jsonl"
        os.environ[local_data.HELDOUT_FILE_ENV] = "heldout.jsonl"

        def files(loader):
            return loader.dataset.dataset.source.load_dataset_kwargs["data_files"]

        for kind in _KINDS:
            with self.subTest(kind=kind):
                config = self._recipe(phi4, _PHI4, kind)
                self.assertEqual(files(config.dataloader), "train.jsonl")
                if config.validator is not None:
                    self.assertEqual(
                        files(config.validator.dataloader), "heldout.jsonl"
                    )

    def test_lora_trains_only_adapters(self):
        for module, hf_config, n_layers in _MODELS:
            with self.subTest(name=module.SPEC.name):
                config = self._recipe(module, hf_config, "lora")
                with torch.device("meta"):
                    model = config.model.build()
                trainable = [k for k, p in model.named_parameters() if p.requires_grad]
                # A and B of each target in every layer.
                self.assertEqual(
                    len(trainable), 2 * len(module.SPEC.lora_targets) * n_layers
                )
                self.assertTrue(all(".lora_" in k for k in trainable))


class TestExampleRecords(unittest.TestCase):
    def test_text_records(self):
        records = _records("pretrain_text.jsonl")
        self.assertTrue(records)
        for row in records:
            self.assertEqual(set(row), {"text"})
            self.assertTrue(row["text"])

    def test_chat_records(self):
        for name in ("chat_train.jsonl", "chat_heldout.jsonl"):
            records = _records(name)
            self.assertTrue(records)
            for row in records:
                user, answer = common.dolly_messages(row)
                self.assertEqual((user["role"], answer["role"]), ("user", "assistant"))
                self.assertIn(row["instruction"], user["content"])
                self.assertEqual(answer["content"], row["response"])

    def test_token_ids_match_transformers(self):
        for module, _, _ in _MODELS:
            assets = os.environ.get(f"{module.SPEC.name.upper()}_HF_ASSETS_PATH")
            with self.subTest(name=module.SPEC.name):
                if not assets:
                    self.skipTest("released tokenizer not provided")
                self._check(module, assets)

    def _check(self, module, assets):
        from transformers import AutoTokenizer

        context = DatasetBuildContext(
            tokenizer=HuggingFaceTokenizer(tokenizer_path=assets),
            max_context_length=4096,
            num_tokens_per_microbatch=4096,
            read_options=grain.ReadOptions(),
        )
        config = (
            module._chat_processor(assets)
            if module is granite4
            else module._chat_processor()
        )
        processor = config.build(context=context)
        hf = AutoTokenizer.from_pretrained(assets)
        kwargs = {"tokenize": True, "return_dict": False}
        if module is smollm3:
            path = common.CHAT_TEMPLATE_DIR / module.SPEC.chat_template
            hf.chat_template = path.read_text()
        if module is granite4:
            kwargs["enable_thinking"] = False

        for row in _records("chat_heldout.jsonl"):
            messages = common.dolly_messages(row)
            sample = processor(row, np.random.default_rng(0))

            full = hf.apply_chat_template(messages, **kwargs)
            prompt = hf.apply_chat_template(
                messages[:1], add_generation_prompt=True, **kwargs
            )
            end = hf.convert_tokens_to_ids(module.SPEC.end_of_turn_token)
            # Granite's template ends with a newline, which training drops.
            full = full[: len(full) - full[::-1].index(end)]
            self.assertEqual(list(sample.input_ids), full[:-1])
            first = len(prompt) - 1
            self.assertTrue((sample.labels[:first] == IGNORE_INDEX).all())
            self.assertEqual(list(sample.labels[first:]), full[len(prompt) :])


if __name__ == "__main__":
    unittest.main()
