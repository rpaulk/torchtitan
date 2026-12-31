# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF <-> TorchTitan names of the windowed vision tower.

HF fuses q, k and v into one ``qkv`` and stores the patch embedding as a Conv3d
kernel.
"""

from typing import Any

import torch

PREFIX = "vision_encoder."
_BLOCK = ("norm1", "norm2", "attn.proj", "gate_proj", "up_proj", "down_proj")
_BLOCK_NAMES = {
    "mlp.gate_proj": "gate_proj",
    "mlp.up_proj": "up_proj",
    "mlp.down_proj": "down_proj",
}
_MERGER = {"ln_q": "norm", "mlp.0": "linear_fc1", "mlp.2": "linear_fc2"}


def vision_from_hf(name: str, value: Any, config: Any) -> dict[str, Any]:
    """Convert one HF tower weight, ``name`` being relative to the tower."""
    if name == "patch_embed.proj.weight":
        return {PREFIX + "patch_embed.weight": value.flatten(1)}
    stem, leaf = name.rsplit(".", 1)
    if stem.startswith("merger."):
        return {f"{PREFIX}merger.{_MERGER[stem[7:]]}.{leaf}": value}
    _, index, module = stem.split(".", 2)
    base = f"{PREFIX}layers.{index}."
    if module == "attn.qkv":
        attn = config.block.attn
        sizes = [attn.wq.out_features, attn.wk.out_features, attn.wv.out_features]
        return {
            f"{base}attn.{n}.{leaf}": part.contiguous()
            for n, part in zip(("wq", "wk", "wv"), value.split(sizes), strict=True)
        }
    module = _BLOCK_NAMES.get(module, module)
    if module not in _BLOCK:
        raise KeyError(f"Unknown vision weight: {name}")
    return {f"{base}{module}.{leaf}": value}


def vision_to_hf(state_dict: dict[str, Any], config: Any) -> dict[str, Any]:
    """Tower-relative HF names for the ``vision_encoder.`` entries (projector excluded)."""
    hf_merger = {v: k for k, v in _MERGER.items()}
    hf_block = {v: k for k, v in _BLOCK_NAMES.items()}
    out = {}
    for key, value in state_dict.items():
        name = key.removeprefix(PREFIX)
        if name == "patch_embed.weight":
            out["patch_embed.proj.weight"] = value.reshape(
                value.shape[0],
                config.in_channels,
                config.temporal_patch_size,
                config.patch_size,
                config.patch_size,
            )
            continue
        stem, leaf = name.rsplit(".", 1)
        if stem.startswith("merger."):
            out[f"merger.{hf_merger[stem[7:]]}.{leaf}"] = value
            continue
        _, index, module = stem.split(".", 2)
        if module in ("attn.wk", "attn.wv"):
            continue
        if module == "attn.wq":
            parts = [
                state_dict[f"{PREFIX}layers.{index}.attn.{n}.{leaf}"]
                for n in ("wq", "wk", "wv")
            ]
            out[f"blocks.{index}.attn.qkv.{leaf}"] = torch.cat(parts)
            continue
        out[f"blocks.{index}.{hf_block.get(module, module)}.{leaf}"] = value
    return out
