# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The LFM2, Falcon-H1, Jamba and OLMo Hybrid recipes and their example records.

Tokenizer tests need the released checkpoints: set
``LFM2_1_2B_HF_ASSETS_PATH``, ``FALCON_H1_1_5B_HF_ASSETS_PATH``,
``JAMBA2_3B_HF_ASSETS_PATH`` and ``OLMO_HYBRID_7B_HF_ASSETS_PATH``.
"""

import json
import os
import unittest
from pathlib import Path
from unittest import mock

import grain.python as grain
import numpy as np
import torch

from torchtitan.components.data.types import DatasetBuildContext
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan_recipes.models import common, falcon_h1, jamba, lfm2, olmo_hybrid

# Copies of released config.json files.
_CONFIGS = Path(__file__).parents[1] / "models"
_MODELS = {
    "lfm2_1_2b": (lfm2, _CONFIGS / "lfm2" / "configs" / "LFM2.5-1.2B-Instruct"),
    "falcon_h1_1_5b": (
        falcon_h1,
        _CONFIGS / "falcon_h1" / "configs" / "Falcon-H1-1.5B-Base",
    ),
    "jamba2_3b": (jamba, _CONFIGS / "jamba" / "configs" / "AI21-Jamba2-3B"),
    "olmo_hybrid_7b": (
        olmo_hybrid,
        _CONFIGS / "olmo_hybrid" / "configs" / "Olmo-Hybrid-7B",
    ),
}
_KINDS = ("pretrain", "cpt", "sft", "lora")
_LAYERS = {"lfm2_1_2b": 16, "falcon_h1_1_5b": 24, "jamba2_3b": 28, "olmo_hybrid_7b": 32}
# Layers that run attention.
_ATTENTION = {"lfm2_1_2b": 6, "falcon_h1_1_5b": 24, "jamba2_3b": 2, "olmo_hybrid_7b": 8}
_EXAMPLES = Path(common.__file__).parent / "examples_hybrid"


def _recipe(name: str, kind: str):
    module, assets = _MODELS[name]
    return getattr(module, f"{name}_{kind}")(str(assets))


def _rows(file: str) -> list[dict]:
    return [json.loads(line) for line in (_EXAMPLES / file).read_text().splitlines()]


class TestRecipes(unittest.TestCase):
    def test_every_recipe_config(self):
        for name in _MODELS:
            for kind in _KINDS:
                with self.subTest(name=name, kind=kind):
                    config = _recipe(name, kind)
                    config.to_dict()
                    self.assertEqual(len(config.model.layers), _LAYERS[name])
                    self.assertIsInstance(
                        config.activation_remat, FullActivationRematConfig
                    )
                    checkpointer = config.checkpointer
                    self.assertEqual(
                        checkpointer.initial_load_in_hf, kind != "pretrain"
                    )
                    self.assertEqual(checkpointer.last_save_in_hf, kind != "lora")
                    self.assertEqual(
                        config.validator is not None, kind in ("sft", "lora")
                    )
                    # Jamba's Mamba blocks and LFM2's conv layers have none;
                    # an LFM2 conv layer's inner op is a depthwise convolution.
                    backends = [
                        type(attention.inner_attention).__qualname__
                        for layer in config.model.layers
                        if (attention := getattr(layer, "attention", None))
                        is not None
                        and hasattr(attention, "rope")
                    ]
                    self.assertEqual(len(backends), _ATTENTION[name])
                    self.assertTrue(all("Flex" in b for b in backends), backends)

    def test_lora_trains_only_adapters(self):
        for name, (module, _) in _MODELS.items():
            with self.subTest(name=name):
                config = _recipe(name, "lora")
                with torch.device("meta"):
                    model = config.model.build()
                trainable = [k for k, p in model.named_parameters() if p.requires_grad]
                self.assertTrue(all(".lora_" in k for k in trainable))
                adapted = {k.split(".lora_")[0].rsplit(".", 1)[-1] for k in trainable}
                self.assertEqual(adapted, set(module.SPEC.lora_targets))


class TestLocalData(unittest.TestCase):
    def test_environment_selects_local_files(self):
        env = {
            "HYBRID_TEXT_DATA": str(_EXAMPLES / "text.jsonl"),
            "HYBRID_CHAT_DATA": str(_EXAMPLES / "chat.jsonl"),
            "HYBRID_CHAT_HELDOUT_DATA": str(_EXAMPLES / "chat_heldout.jsonl"),
        }
        env["HYBRID_STEPS"] = "4"
        with mock.patch.dict(os.environ, env):
            text = _recipe("lfm2_1_2b", "cpt").dataloader.dataset.dataset
            sft = _recipe("lfm2_1_2b", "sft")
        self.assertEqual(len(text.source.build()), 8)
        self.assertEqual(len(sft.dataloader.dataset.dataset.source.build()), 8)
        self.assertEqual(sft.training.steps, 4)
        heldout = sft.validator.dataloader.dataset.dataset
        self.assertEqual(len(heldout.source.build()), 4)
        # The shared C4 recipe is left alone.
        default = _recipe("lfm2_1_2b", "cpt").dataloader.dataset.dataset
        self.assertEqual(default.source.path, "allenai/c4")

    def test_record_formats(self):
        for row in _rows("text.jsonl"):
            self.assertEqual(set(row), {"text"})
            self.assertTrue(row["text"])
        for file in ("chat.jsonl", "chat_heldout.jsonl"):
            for row in _rows(file):
                self.assertEqual(set(row), {"instruction", "context", "response"})
                messages = common.dolly_messages(row)
                self.assertEqual([m["role"] for m in messages], ["user", "assistant"])


class TestTokenized(unittest.TestCase):
    def test_processors_parse_the_records(self):
        from transformers import AutoTokenizer

        for name, (module, _) in _MODELS.items():
            assets = os.environ.get(f"{name.upper()}_HF_ASSETS_PATH")
            with self.subTest(name=name):
                if not assets:
                    self.skipTest("released tokenizer not provided")
                context = DatasetBuildContext(
                    tokenizer=HuggingFaceTokenizer(tokenizer_path=assets),
                    max_context_length=4096,
                    num_tokens_per_microbatch=4096,
                    read_options=grain.ReadOptions(),
                )
                rng = np.random.default_rng(0)
                sft = _recipe(name, "sft").dataloader.dataset.dataset
                chat = sft.processor.build(context=context)
                pretrain = _recipe(name, "cpt").dataloader.dataset.dataset
                text = pretrain.processor.build(context=context)
                for row in _rows("text.jsonl"):
                    self.assertGreater(len(text(row, rng).input_ids), 10)

                hf = AutoTokenizer.from_pretrained(assets)
                template = common.CHAT_TEMPLATE_DIR / module.SPEC.chat_template
                hf.chat_template = template.read_text()
                eot = hf.convert_tokens_to_ids(module.SPEC.end_of_turn_token)
                for row in _rows("chat.jsonl") + _rows("chat_heldout.jsonl"):
                    messages = common.dolly_messages(row)
                    sample = chat(row, rng)
                    full = hf.apply_chat_template(
                        messages, tokenize=True, return_dict=False
                    )
                    prompt = hf.apply_chat_template(
                        messages[:1],
                        tokenize=True,
                        add_generation_prompt=True,
                        return_dict=False,
                    )
                    # Templates that end with a newline drop it in the processor.
                    if full[-1] != eot:
                        full = full[: len(full) - full[::-1].index(eot)]
                    self.assertEqual(list(sample.input_ids), full[:-1])
                    first = len(prompt) - 1
                    self.assertTrue((sample.labels[:first] == IGNORE_INDEX).all())
                    self.assertEqual(list(sample.labels[first:]), full[len(prompt) :])

    def test_lfm2_template_matches_released(self):
        assets = os.environ.get("LFM2_1_2B_HF_ASSETS_PATH")
        if not assets:
            self.skipTest("released tokenizer not provided")
        from transformers import AutoTokenizer

        hf = AutoTokenizer.from_pretrained(assets)
        ours = (common.CHAT_TEMPLATE_DIR / lfm2.SPEC.chat_template).read_text()
        for row in _rows("chat.jsonl"):
            messages = common.dolly_messages(row)
            for turns, prompt in ((messages, False), (messages[:1], True)):
                kwargs = dict(tokenize=False, add_generation_prompt=prompt)
                self.assertEqual(
                    hf.apply_chat_template(turns, chat_template=ours, **kwargs),
                    hf.apply_chat_template(turns, **kwargs),
                )


if __name__ == "__main__":
    unittest.main()
