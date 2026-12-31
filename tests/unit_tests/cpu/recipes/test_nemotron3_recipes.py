# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Nemotron 3 Ultra recipes: what a full-weight 32-GPU run depends on."""

import json

import pytest

from torchtitan.models.nemotron3.flavors import _DEBUG_CONFIG

from torchtitan_recipes.models import nemotron3 as recipes


@pytest.fixture
def assets(tmp_path):
    # The released sizes read config.json; a tiny one is enough to build a config.
    settings = dict(_DEBUG_CONFIG, max_position_embeddings=262144)
    (tmp_path / "config.json").write_text(json.dumps(settings))
    return str(tmp_path)


@pytest.mark.parametrize("name", ["pretrain", "cpt", "sft"])
def test_full_weight_recipes_train_in_bfloat16(name, assets):
    config = getattr(recipes, f"nemotron_3_ultra_550b_{name}")(assets)
    assert config.precision.dtype == "bfloat16"
    assert config.checkpointer.initial_load_in_hf == (name != "pretrain")


def test_sft_renders_the_released_template_with_thinking_off(assets):
    config = recipes.nemotron_3_ultra_550b_sft(assets)
    processor = config.dataloader.dataset.dataset.processor
    assert processor.chat_template_path == f"{assets}/chat_template.jinja"
    assert "enable_thinking = false" in processor.chat_template_prefix
