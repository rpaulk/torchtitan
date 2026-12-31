# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The recipes of ``torchtitan_recipes.models.europe``."""

import json
import tempfile
import unittest
from pathlib import Path

from torchtitan_recipes.models import common, europe

# Tiny config.json files of each family's HF architecture.
_LLAMA = dict(
    model_type="llama",
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=32768,
    rms_norm_eps=1e-5,
    rope_theta=10000.0,
    vocab_size=128,
)
_NEMOTRON = dict(
    model_type="nemotron",
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    max_position_embeddings=131072,
    norm_eps=1e-5,
    rope_theta=2000000.0,
    partial_rotary_factor=0.5,
    vocab_size=128,
)


# The released MinervaE config.json's shape, cut to two layers.
_MINERVAE = dict(
    attention_bias=True,
    head_dim=64,
    hidden_size=128,
    intermediate_size=128,
    initializer_range=0.02,
    layer_types=["sliding_attention", "full_attention"],
    max_position_embeddings=131072,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_experts_per_tok=2,
    num_hidden_layers=2,
    num_local_experts=4,
    pad_token_id=0,
    rms_norm_eps=1e-5,
    rope_scaling=dict(
        rope_type="yarn",
        factor=32.0,
        beta_fast=32.0,
        beta_slow=1.0,
        original_max_position_embeddings=4096,
        truncate=False,
    ),
    rope_theta=150000,
    sliding_window=128,
    swiglu_limit=7.0,
    vocab_size=128064,
)


class TestEuropeRecipes(unittest.TestCase):
    def test_recipes_use_flex_and_the_right_checkpoints(self):
        cases = (
            ("salamandra_7b", "salamandra_7b", _LLAMA),
            ("alia_40b", "alia_40b", _LLAMA),
            ("minervae_20b", "minervae_20b", _MINERVAE),
            ("luciole_23b", "luciole_23b_instruct", _NEMOTRON),
        )
        for base, tuned, hf in cases:
            with tempfile.TemporaryDirectory() as tmp:
                Path(tmp, "config.json").write_text(json.dumps(hf))
                for name in (
                    f"{base}_pretrain",
                    f"{base}_cpt",
                    f"{tuned}_sft",
                    f"{tuned}_lora",
                ):
                    with self.subTest(name):
                        config = getattr(europe, name)(tmp)
                        config.to_dict()
                        for layer in config.model.layers:
                            inner = layer.attention.inner_attention
                            self.assertIn("Flex", type(inner).__qualname__)
                        self.assertEqual(
                            config.checkpointer.initial_load_in_hf,
                            not name.endswith("pretrain"),
                        )
                        if name.endswith(("sft", "lora")):
                            self.assertIsInstance(
                                config.dataloader.dataset.dataset.processor,
                                common.TemplateChatProcessor.Config,
                            )

    def test_every_model_has_four_recipes(self):
        for spec in europe.SPECS:
            tuned = europe._chat_spec(spec).name
            for name in (
                f"{spec.name}_pretrain",
                f"{spec.name}_cpt",
                f"{tuned}_sft",
                f"{tuned}_lora",
            ):
                self.assertTrue(callable(getattr(europe, name, None)), name)


if __name__ == "__main__":
    unittest.main()
