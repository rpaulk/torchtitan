# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Nemotron 3 config helpers: layer pattern parsing on the real released patterns."""

import pytest

from torchtitan.models.nemotron3.config import layer_types, load_config

_LIGHTNING_BLOCKS = ["mamba", "moe", "mamba", "moe", "mamba", "attention", "moe", "mamba", "moe", "mamba", "moe", "mamba", "attention", "moe", "mamba", "moe", "mamba", "moe", "mamba", "attention", "moe", "mamba", "moe", "mamba", "moe", "mamba", "attention", "moe", "mamba", "moe", "mamba", "moe", "mamba", "attention", "moe", "mamba", "moe", "mamba", "moe", "mamba", "moe", "mamba", "attention", "moe", "mamba", "moe", "mamba", "moe", "mamba", "moe", "mamba", "moe"]

PATTERNS = {
    "nano-4b": "M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-",
    "nano-30b": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
}


@pytest.mark.parametrize(
    "name,expected_len", [("nano-4b", 42), ("nano-30b", 52)]
)
def test_pattern_layer_counts(name, expected_len):
    types = layer_types({"hybrid_override_pattern": PATTERNS[name]})
    assert len(types) == expected_len


def test_lightning_layers_block_type_list_maps_to_52_layers():
    # Nemotron-3.5-Lightning config.json "layers_block_type" (mamba/moe/attention, 52 entries)
    types = layer_types({"layers_block_type": _LIGHTNING_BLOCKS})
    assert len(types) == 52
    assert types[:6] == ["mamba", "moe", "mamba", "moe", "mamba", "attention"]
    assert types.count("mamba") == 23
    assert types.count("moe") == 23
    assert types.count("attention") == 6


def test_pattern_letters_map_to_block_types():
    types = layer_types({"hybrid_override_pattern": "M-*E"})
    assert types == ["mamba", "mlp", "attention", "moe"]


def test_layers_block_type_list_is_accepted():
    cfg = {"layers_block_type": ["linear_attention", "mlp", "full_attention", "moe"]}
    assert layer_types(cfg) == ["mamba", "mlp", "attention", "moe"]


def test_released_block_names_are_accepted():
    cfg = {"layers_block_type": ["mamba", "attention", "moe"]}
    assert layer_types(cfg) == ["mamba", "attention", "moe"]


def test_unknown_block_name_raises():
    with pytest.raises(ValueError):
        layer_types({"layers_block_type": ["mamba", "bogus"]})


def test_unknown_letter_raises():
    with pytest.raises(ValueError):
        layer_types({"hybrid_override_pattern": "MX"})


def test_load_config_reads_folder_or_file(tmp_path):
    (tmp_path / "config.json").write_text('{"hybrid_override_pattern": "M*"}')
    assert layer_types(load_config(tmp_path)) == ["mamba", "attention"]
    assert layer_types(load_config(tmp_path / "config.json")) == ["mamba", "attention"]
