# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Released V-JEPA 2 weights to this model's FQNs.

The original ``.pth`` holds the encoder, predictor and teacher
(``target_encoder``) separately and is the one to continue pretraining from.
The Hugging Face safetensors hold the encoder and predictor only; there the
teacher starts as a copy of the encoder.

Write a model-only DCP checkpoint for ``checkpointer.initial_load_path``::

    python -m scripts.vjepa.convert model.pth out_dir
"""

import re
import sys
from typing import Any

import torch

_META_BLOCK = {
    "norm1": "attention_norm",
    "attn.qkv": "attention.qkv",
    "attn.proj": "attention.proj",
    "norm2": "ffn_norm",
    "mlp.fc1": "mlp.fc1",
    "mlp.fc2": "mlp.fc2",
}

_HF_BLOCK = {
    "norm1": "attention_norm",
    "attention.proj": "attention.proj",
    "norm2": "ffn_norm",
    "mlp.fc1": "mlp.fc1",
    "mlp.fc2": "mlp.fc2",
}


def _meta_module(sd: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    tokens: dict[int, torch.Tensor] = {}
    renames = {
        "patch_embed.proj": "patch_embed",
        "predictor_embed": "embed",
        "predictor_norm": "norm",
        "predictor_proj": "proj",
        "norm": "norm",
    }
    for key, value in sd.items():
        key = key.removeprefix("module.").removeprefix("backbone.")
        if key in ("pos_embed", "predictor_pos_embed"):
            continue  # Unused with RoPE.
        if match := re.fullmatch(r"mask_tokens\.(\d+)", key):
            tokens[int(match[1])] = value
        elif match := re.fullmatch(r"(?:predictor_)?blocks\.(\d+)\.(.+)\.(\w+)", key):
            out[f"{prefix}layers.{match[1]}.{_META_BLOCK[match[2]]}.{match[3]}"] = value
        else:
            module, param = key.rsplit(".", 1)
            out[f"{prefix}{renames[module]}.{param}"] = value
    if tokens:
        out[f"{prefix}mask_tokens"] = torch.stack(
            [tokens[i] for i in range(len(tokens))]
        )
    return out


def from_meta(checkpoint: dict[str, Any]) -> dict[str, torch.Tensor]:
    """State dict of ``VJepa2Model`` from the original ``.pth`` dict."""
    return {
        **_meta_module(checkpoint["encoder"], "encoder."),
        **_meta_module(checkpoint["predictor"], "predictor."),
        **_meta_module(checkpoint["target_encoder"], "target_encoder."),
    }


def from_hf(hf: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """State dict of ``VJepa2Model`` from a ``transformers`` ``VJEPA2Model`` one."""
    hf = dict(hf)
    out: dict[str, torch.Tensor] = {}
    for key in list(hf):
        if match := re.fullmatch(r"(.+)\.attention\.query\.(\w+)", key):
            prefix, param = match[1], match[2]
            fused = torch.cat(
                [
                    hf.pop(f"{prefix}.attention.{name}.{param}")
                    for name in ("query", "key", "value")
                ]
            )
            prefix = prefix.replace(".layer.", ".layers.")
            out[f"{prefix}.attention.qkv.{param}"] = fused
    renames = {
        "encoder.embeddings.patch_embeddings.proj": "encoder.patch_embed",
        "encoder.layernorm": "encoder.norm",
        "predictor.embeddings.predictor_embeddings": "predictor.embed",
        "predictor.layernorm": "predictor.norm",
        "predictor.proj": "predictor.proj",
    }
    for key, value in hf.items():
        if key == "predictor.embeddings.mask_tokens":
            out["predictor.mask_tokens"] = value
        elif match := re.fullmatch(r"(\w+)\.layer\.(\d+)\.(.+)\.(\w+)", key):
            out[
                f"{match[1]}.layers.{match[2]}.{_HF_BLOCK[match[3]]}.{match[4]}"
            ] = value
        else:
            module, param = key.rsplit(".", 1)
            out[f"{renames[module]}.{param}"] = value
    out.update(
        {
            f"target_encoder.{k.removeprefix('encoder.')}": v.clone()
            for k, v in out.items()
            if k.startswith("encoder.")
        }
    )
    return out


def load_released(path: str) -> dict[str, torch.Tensor]:
    """``path`` is an original ``.pth`` or a Hugging Face ``.safetensors``."""
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return from_hf(load_file(path))
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return from_meta(checkpoint)


def main() -> None:
    import torch.distributed.checkpoint as dcp

    source, target = sys.argv[1], sys.argv[2]
    state_dict = {k: v.contiguous().clone() for k, v in load_released(source).items()}
    dcp.save(state_dict, checkpoint_id=target)
    print(f"Wrote {len(state_dict)} tensors to {target}")


if __name__ == "__main__":
    main()
