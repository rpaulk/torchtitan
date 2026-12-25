# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma 4 recipes: they start from the HF weights, at a sequence length that fits."""

import pytest

from torchtitan.experiments.gemma4 import Gemma4Model

from torchtitan_recipes.models import gemma4 as recipes

_RECIPES = [
    f"gemma4_{size}{suffix}"
    for size in ("e2b", "e4b", "12b", "26b_a4b", "31b")
    for suffix in ("", "_it")
]


@pytest.mark.parametrize("name", _RECIPES)
def test_recipe_loads_hf_weights(name):
    config = getattr(recipes, name)()
    assert config.checkpointer is not None, "recipe would train from random weights"
    assert config.checkpointer.initial_load_in_hf
    # TrainingEngine builds the adapter from the model class; the load needs it.
    assert Gemma4Model.state_dict_adapter_cls is not None


@pytest.mark.parametrize("name", _RECIPES)
def test_recipe_seq_len(name):
    """The default is not the HF context: global layers need ~3 bytes * T^2 (200 GiB at 262k)."""
    for seq_len, expected in ((None, 16384), (4096, 4096)):
        config = getattr(recipes, name)(seq_len)
        assert config.model.max_context_length == expected
        assert config.training.num_tokens_per_microbatch_per_dp_rank == expected
