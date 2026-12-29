# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Read a Nemotron 3 config.json and map its layer types."""

import json
from pathlib import Path

MAMBA, ATTENTION, MLP, MOE = "mamba", "attention", "mlp", "moe"

# hybrid_override_pattern letters, as in HF configuration_nemotron_h.py
_PATTERN_TO_TYPE = {"M": MAMBA, "-": MLP, "*": ATTENTION, "E": MOE}
# HF names (linear_attention/full_attention) and the released names (mamba/attention) both occur.
_NAMES = {
    "linear_attention": MAMBA,
    "mamba": MAMBA,
    "mlp": MLP,
    "full_attention": ATTENTION,
    "attention": ATTENTION,
    "moe": MOE,
}


def load_config(path: str | Path) -> dict:
    """Read a Nemotron 3 config.json (path may be the file or its folder)."""
    p = Path(path)
    if p.is_dir():
        p = p / "config.json"
    with p.open() as f:
        return json.load(f)


def block_types(names: list[str]) -> list[str]:
    """Map ``layers_block_type`` / ``mtp_layers_block_type`` entries."""
    unknown = set(names) - set(_NAMES)
    if unknown:
        raise ValueError(f"unknown block types: {sorted(unknown)}")
    return [_NAMES[t] for t in names]


def layer_types(config: dict) -> list[str]:
    """Per-layer block types: mamba, mlp, attention or moe."""
    if "layers_block_type" in config:
        return block_types(config["layers_block_type"])
    return _from_pattern(config["hybrid_override_pattern"])


def mtp_layer_types(config: dict) -> list[str]:
    """Block types of the MTP head. 3 Super gives them as ``mtp_hybrid_override_pattern``."""
    if "mtp_layers_block_type" in config:
        return block_types(config["mtp_layers_block_type"])
    # HF's default is attention then MoE.
    return _from_pattern(config.get("mtp_hybrid_override_pattern", "*E"))


def _from_pattern(pattern: str) -> list[str]:
    unknown = set(pattern) - set(_PATTERN_TO_TYPE)
    if unknown:
        raise ValueError(f"unknown hybrid_override_pattern letters: {sorted(unknown)}")
    return [_PATTERN_TO_TYPE[c] for c in pattern]
