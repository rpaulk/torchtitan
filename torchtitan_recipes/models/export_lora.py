# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Merge a LoRA recipe's final DCP export into the weights and write HF safetensors.

    python -m torchtitan_recipes.models.export_lora --model olmo3 \
        --input_dir outputs/checkpoint_olmo3_7b_lora/exports/step-1000 \
        --output_dir merged_hf --hf_assets_path ./assets/hf/Olmo-3-1025-7B
"""

import argparse
import importlib
import shutil
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file
from torchtitan.components.checkpointer.base import ModelWrapper
from torchtitan.models.base.module import Module

_MODELS = (
    "apertus",
    "apriel",
    "falcon_h1",
    "granite4",
    "jamba",
    "lfm2",
    "marin",
    "mistral_small3",
    "olmo3",
    "olmo_hybrid",
    "phi4",
    "rnj1",
    "smollm3",
)
_LORA_A = ".lora_a.weight"
_LORA_B = ".lora_b.weight"


def merge_lora(
    state_dict: dict[str, torch.Tensor], *, rank: int, alpha: float
) -> dict[str, torch.Tensor]:
    """Return ``state_dict`` with each adapter pair added to its base weight.

    The merge is done in fp32, and the merged weights stay fp32: rounding to
    bf16 would drop much of a small update.
    """
    merged = {
        key: value
        for key, value in state_dict.items()
        if not key.endswith((_LORA_A, _LORA_B))
    }
    for key, lora_a in state_dict.items():
        if not key.endswith(_LORA_A):
            continue
        prefix = key.removesuffix(_LORA_A)
        lora_b = state_dict[prefix + _LORA_B]
        base = prefix + ".weight"
        update = lora_b.float() @ lora_a.float()
        merged[base] = state_dict[base].float() + alpha / rank * update
    return merged


def export(
    model: str,
    input_dir: str,
    output_dir: str,
    hf_assets_path: str,
    name: str | None = None,
) -> None:
    """``name`` is the recipe prefix, for modules that hold several models."""
    recipes = importlib.import_module(f"{__package__}.{model}")
    config = getattr(recipes, f"{name or recipes.SPEC.name}_lora")(hf_assets_path)
    with torch.device("cpu"):
        module = config.model.build()
    state_dict = ModelWrapper(module).snapshot_state_dict()
    dcp.load(state_dict, checkpoint_id=input_dir)

    # The recipe's LoRATransform settings.
    lora = next(
        cfg
        for _, cfg, _, _ in config.model.traverse(Module.Config, recurse=True)
        if hasattr(cfg, "rank") and hasattr(cfg, "alpha")
    )
    merged = merge_lora(state_dict, rank=lora.rank, alpha=lora.alpha)
    adapter = type(module).state_dict_adapter_cls(config.model, hf_assets_path)
    hf_state_dict = adapter.to_hf_export(merged)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_file(
        {key: value.contiguous().clone() for key, value in hf_state_dict.items()},
        out / "model.safetensors",
        metadata={"format": "pt"},
    )
    for name in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ):
        if (Path(hf_assets_path) / name).exists():
            shutil.copy(Path(hf_assets_path) / name, out / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=_MODELS, required=True)
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--hf_assets_path", required=True)
    parser.add_argument(
        "--name", help="Recipe prefix, e.g. marin_32b; needed for marin and rnj1."
    )
    args = parser.parse_args()
    export(
        args.model, args.input_dir, args.output_dir, args.hf_assets_path, args.name
    )


if __name__ == "__main__":
    main()
