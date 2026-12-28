# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Config helpers for Nemotron-H: read config.json and map the hybrid layer pattern."""

import json
from pathlib import Path

# hybrid_override_pattern letters, as in HF configuration_nemotron_h.py
_PATTERN_TO_TYPE = {
    "M": "mamba",
    "-": "mlp",
    "*": "attention",
    "E": "moe",
}


def load_config(path: str | Path) -> dict:
    """Read a Nemotron-H config.json (path may be the file or its folder)."""
    p = Path(path)
    if p.is_dir():
        p = p / "config.json"
    with p.open() as f:
        return json.load(f)


def layer_types(config: dict) -> list[str]:
    """Per-layer block types: mamba, mlp, attention or moe."""
    if "layers_block_type" in config:
        # HF names (linear_attention/full_attention) and the released names (mamba/attention) both occur.
        names = {
            "linear_attention": "mamba",
            "mamba": "mamba",
            "mlp": "mlp",
            "full_attention": "attention",
            "attention": "attention",
            "moe": "moe",
        }
        unknown = set(config["layers_block_type"]) - set(names)
        if unknown:
            raise ValueError(f"unknown layers_block_type entries: {sorted(unknown)}")
        return [names[t] for t in config["layers_block_type"]]
    pattern = config["hybrid_override_pattern"]
    unknown = set(pattern) - set(_PATTERN_TO_TYPE)
    if unknown:
        raise ValueError(f"unknown hybrid_override_pattern letters: {sorted(unknown)}")
    return [_PATTERN_TO_TYPE[c] for c in pattern]
