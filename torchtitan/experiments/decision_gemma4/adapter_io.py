# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Convert between this experiment's parameters and the released GEV file formats.

- adapter: PEFT ``adapter/`` on HF ``Gemma4ForConditionalGeneration``;
- head: ``head.safetensors`` with fp32 ``proj.weight [24, D]`` and ``proj.bias [24]``.

torchtitan's fused ``w13`` LoRA shares one A between gate and up, while PEFT has
one per projection. Export writes the shared A twice. Loading an adapter whose two
A differ (the released one) stacks them, so the native rank must be twice the
adapter's.

Usage (LoRA step checkpoint to PEFT adapter + head):
  python -m torchtitan.experiments.decision_gemma4.adapter_io \
    --checkpoint outputs/lora_slots/checkpoint/step-150 --out outputs/lora_slots/peft
"""

import argparse
import json
import re
from pathlib import Path

import torch
from safetensors.torch import save_file

PEFT_PREFIX = "base_model.model.model.language_model."
# native module (under "layers.N.") -> HF module
_MODULES = {
    "attention.qkv_linear.wq": "self_attn.q_proj",
    "attention.qkv_linear.wk": "self_attn.k_proj",
    "attention.qkv_linear.wv": "self_attn.v_proj",
    "attention.wo": "self_attn.o_proj",
    "feed_forward.w2": "mlp.down_proj",
}
_HF_MODULES = {v: k for k, v in _MODULES.items()}
_W13 = "feed_forward.w13"
_PEFT_KEY = re.compile(
    re.escape(PEFT_PREFIX) + r"layers\.(\d+)\.(.+)\.lora_(A|B)\.weight"
)
_NATIVE_KEY = re.compile(r"layers\.(\d+)\.(.+)\.lora_(a|b)\.weight")


def native_to_peft(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """LoRA entries of a native state dict under PEFT keys; other entries are skipped."""
    out = {}
    for key, value in state_dict.items():
        m = _NATIVE_KEY.fullmatch(key)
        if m is None:
            continue
        layer, module, side = m.group(1), m.group(2), m.group(3).upper()
        prefix = f"{PEFT_PREFIX}layers.{layer}."
        if module == _W13:
            for i, name in enumerate(("mlp.gate_proj", "mlp.up_proj")):
                part = value if side == "A" else value[i]
                out[f"{prefix}{name}.lora_{side}.weight"] = part.clone()
        else:
            out[f"{prefix}{_MODULES[module]}.lora_{side}.weight"] = value.clone()
    return out


def peft_to_native(
    peft_state_dict: dict[str, torch.Tensor],
    *,
    rank: int,
    alpha: float,
    peft_rank: int,
    peft_alpha: float,
) -> dict[str, torch.Tensor]:
    """Native ``lora_a``/``lora_b`` tensors of rank ``rank`` computing the same update.

    Unused rank is zero. ``B`` absorbs the difference in ``alpha / rank``.
    """
    scale = (peft_alpha / peft_rank) / (alpha / rank)
    modules: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
    for key, value in peft_state_dict.items():
        m = _PEFT_KEY.fullmatch(key)
        if m is None:
            raise KeyError(f"unexpected adapter key {key}")
        modules.setdefault((m.group(1), m.group(2)), {})[m.group(3)] = value

    def pad(a: torch.Tensor, b: torch.Tensor):
        if a.shape[0] > rank:
            raise ValueError(f"adapter needs rank {a.shape[0]}, model has {rank}")
        a_full = a.new_zeros(rank, a.shape[1])
        a_full[: a.shape[0]] = a
        b_full = b.new_zeros(*b.shape[:-1], rank)
        b_full[..., : b.shape[-1]] = b * scale
        return a_full, b_full

    out = {}

    def add(layer: str, module: str, a: torch.Tensor, b: torch.Tensor) -> None:
        a, b = pad(a, b)
        out[f"layers.{layer}.{module}.lora_a.weight"] = a
        out[f"layers.{layer}.{module}.lora_b.weight"] = b

    for (layer, module), parts in modules.items():
        if module == "mlp.up_proj":
            continue
        if module == "mlp.gate_proj":
            up = modules[(layer, "mlp.up_proj")]
            gate_a, gate_b = parts["A"], parts["B"]
            if torch.equal(gate_a, up["A"]):
                add(layer, _W13, gate_a, torch.stack([gate_b, up["B"]]))
                continue
            zero = torch.zeros_like(gate_b)
            add(
                layer,
                _W13,
                torch.cat([gate_a, up["A"]]),
                torch.stack(
                    [
                        torch.cat([gate_b, zero], dim=1),
                        torch.cat([zero, up["B"]], dim=1),
                    ]
                ),
            )
        else:
            add(layer, _HF_MODULES[module], parts["A"], parts["B"])
    return out


def head_to_release(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        "proj.weight": state_dict["lm_head.weight"].float().contiguous(),
        "proj.bias": state_dict["lm_head.bias"].float().contiguous(),
    }


def head_from_release(head: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {"lm_head.weight": head["proj.weight"], "lm_head.bias": head["proj.bias"]}


def read_checkpoint(folder: str) -> dict[str, torch.Tensor]:
    """The adapter and head tensors of a torchtitan step checkpoint (DCP).

    Step checkpoints store model entries under their FQNs, next to the optimizer
    and dataloader states.
    """
    from torch.distributed import checkpoint as dcp

    metadata = dcp.FileSystemReader(folder).read_metadata().state_dict_metadata
    state = {
        key: torch.empty(value.size, dtype=value.properties.dtype)
        for key, value in metadata.items()
        if key.startswith(("layers.", "lm_head."))
    }
    dcp.load(state, checkpoint_id=folder)
    return state


def write_export(
    state_dict: dict[str, torch.Tensor], out: Path, *, rank: int, alpha: float
) -> None:
    """Write ``out/adapter/`` (PEFT) and, if the model has a slots head, ``out/head.safetensors``."""
    adapter = native_to_peft(state_dict)
    if not adapter:
        raise ValueError("The state dict holds no LoRA weights")
    (out / "adapter").mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.float() for k, v in adapter.items()},
        out / "adapter" / "adapter_model.safetensors",
    )
    config = {
        "peft_type": "LORA",
        "base_model_name_or_path": "google/gemma-4-26B-A4B-it",
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": r"model\.language_model\.layers\.\d+\."
        r"(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)",
    }
    (out / "adapter" / "adapter_config.json").write_text(json.dumps(config, indent=1))
    if "lm_head.bias" in state_dict:
        save_file(head_to_release(state_dict), out / "head.safetensors")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=64.0)
    args = parser.parse_args()
    write_export(
        read_checkpoint(args.checkpoint), args.out, rank=args.rank, alpha=args.alpha
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
