# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Every recipe config, the LoRA merge and the chat data.

The chat template test needs the released tokenizers: set
``OLMO3_7B_HF_ASSETS_PATH`` / ``APERTUS_8B_HF_ASSETS_PATH``.
"""

import importlib
import os
import unittest
from pathlib import Path

import grain.python as grain
import numpy as np
import torch

from torchtitan.components.data.types import DatasetBuildContext
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan_recipes.models import apertus, common, olmo3
from torchtitan_recipes.models.export_lora import _MODELS as _EXPORTABLE, merge_lora

# Copies of the released config.json files.
_CONFIGS = Path(__file__).parents[1] / "models"
_MODELS = {
    "olmo3_7b": (olmo3, _CONFIGS / "olmo3" / "configs" / "Olmo-3-1025-7B"),
    "apertus_8b": (apertus, _CONFIGS / "apertus" / "configs" / "Apertus-8B-2509"),
}
_KINDS = ("pretrain", "cpt", "sft", "lora")


def _recipe(name: str, kind: str):
    module, assets = _MODELS[name]
    return getattr(module, f"{name}_{kind}")(str(assets))


class TestRecipes(unittest.TestCase):
    def test_every_recipe_config(self):
        for name in _MODELS:
            for kind in _KINDS:
                with self.subTest(name=name, kind=kind):
                    config = _recipe(name, kind)
                    config.to_dict()
                    self.assertEqual(len(config.model.layers), 32)
                    checkpointer = config.checkpointer
                    self.assertEqual(
                        checkpointer.initial_load_in_hf, kind != "pretrain"
                    )
                    self.assertEqual(checkpointer.last_save_in_hf, kind != "lora")
                    self.assertEqual(
                        config.validator is not None, kind in ("sft", "lora")
                    )
                    inner = config.model.layers[0].attention.inner_attention
                    self.assertIn("Flex", type(inner).__qualname__)

    def test_lora_trains_only_adapters(self):
        for name, (module, _) in _MODELS.items():
            with self.subTest(name=name):
                config = _recipe(name, "lora")
                with torch.device("meta"):
                    model = config.model.build()
                trainable = [k for k, p in model.named_parameters() if p.requires_grad]
                # A and B of each target in each of the 32 layers.
                self.assertEqual(len(trainable), 2 * len(module.SPEC.lora_targets) * 32)
                self.assertTrue(all(".lora_" in k for k in trainable))


class TestMergeLora(unittest.TestCase):
    def test_merged_weight_equals_base_plus_adapter(self):
        generator = torch.Generator().manual_seed(0)
        # A stacked projection (two output matrices), as in OLMo's w13.
        weight = torch.randn(2, 6, 5, generator=generator).bfloat16()
        lora_a = torch.randn(3, 5, generator=generator)
        lora_b = torch.randn(2, 6, 3, generator=generator)
        other = torch.ones(2)
        merged = merge_lora(
            {
                "w13.weight": weight,
                "w13.lora_a.weight": lora_a,
                "w13.lora_b.weight": lora_b,
                "norm.weight": other,
            },
            rank=3,
            alpha=6.0,
        )
        self.assertEqual(set(merged), {"w13.weight", "norm.weight"})
        x = torch.randn(5, generator=generator)
        expected = weight.float() @ x + 2.0 * (lora_b @ (lora_a @ x))
        torch.testing.assert_close(merged["w13.weight"] @ x, expected)
        self.assertIs(merged["norm.weight"], other)


class TestExportModels(unittest.TestCase):
    def test_every_exportable_model_has_its_lora_recipe(self):
        for model in _EXPORTABLE:
            with self.subTest(model=model):
                recipes = importlib.import_module(f"torchtitan_recipes.models.{model}")
                specs = [
                    value
                    for value in vars(recipes).values()
                    if isinstance(value, common.ModelSpec)
                ]
                self.assertTrue(specs)
                for spec in specs:
                    self.assertTrue(callable(getattr(recipes, f"{spec.name}_lora")))


class TestChatData(unittest.TestCase):
    def test_dolly_messages(self):
        row = {"instruction": "Q", "context": "C", "response": "A"}
        self.assertEqual(common.dolly_messages(row)[0]["content"], "Q\n\nC")
        row["context"] = ""
        self.assertEqual(common.dolly_messages(row)[0]["content"], "Q")

    def test_processor_matches_transformers(self):
        for name, (module, _) in _MODELS.items():
            assets = os.environ.get(f"{name.upper()}_HF_ASSETS_PATH")
            with self.subTest(name=name):
                if not assets:
                    self.skipTest("released tokenizer not provided")
                self._check(module.SPEC, assets)

    def _check(self, spec, assets):
        from transformers import AutoTokenizer

        context = DatasetBuildContext(
            tokenizer=HuggingFaceTokenizer(tokenizer_path=assets),
            max_context_length=4096,
            num_tokens_per_microbatch=4096,
            read_options=grain.ReadOptions(),
        )
        processor = common.TemplateChatProcessor.Config(
            messages_fn=common.dolly_messages,
            chat_template_path=str(common.CHAT_TEMPLATE_DIR / spec.chat_template),
            end_of_turn_token=spec.end_of_turn_token,
        ).build(context=context)
        hf = AutoTokenizer.from_pretrained(assets)
        hf.chat_template = (common.CHAT_TEMPLATE_DIR / spec.chat_template).read_text()
        row = {"instruction": "Name a colour.", "context": "", "response": "Blue."}
        messages = common.dolly_messages(row)

        sample = processor(row, np.random.default_rng(0))

        full = hf.apply_chat_template(messages, tokenize=True, return_dict=False)
        prompt = hf.apply_chat_template(
            messages[:1], tokenize=True, add_generation_prompt=True, return_dict=False
        )
        self.assertEqual(list(sample.input_ids), full[:-1])
        first = len(prompt) - 1
        self.assertTrue((sample.labels[:first] == IGNORE_INDEX).all())
        self.assertEqual(list(sample.labels[first:]), full[len(prompt) :])


if __name__ == "__main__":
    unittest.main()
