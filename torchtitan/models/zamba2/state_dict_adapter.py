# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF Zamba2ForCausalLM <-> TorchTitan names.

HF registers each shared block under every hybrid layer that uses it, and saves
it under the first of them. ``to_hf`` writes those names only; ``from_hf``
accepts every alias, so a live HF ``state_dict()`` loads too. HF's RoPE is
rotate-half, so Q and K rows are not permuted.
"""

from __future__ import annotations

import re
from typing import Any, TYPE_CHECKING

from torchtitan.models.base.state_dict_adapter import StateDictAdapter

if TYPE_CHECKING:
    from .model import Zamba2Model

_ROOT = {
    "model.embed_tokens.weight": "tok_embeddings.weight",
    "model.final_layernorm.weight": "norm.weight",
    "lm_head.weight": "lm_head.weight",
}
_MAMBA_LAYER = {
    "input_layernorm.weight": "mamba_norm.weight",
    **{
        f"mamba.{name}": f"mamba.{name}"
        for name in (
            "dt_bias",
            "A_log",
            "D",
            "in_proj.weight",
            "conv1d.weight",
            "conv1d.bias",
            "norm.weight",
            "out_proj.weight",
        )
    },
}
_BLOCK = {
    "input_layernorm.weight": "attention_norm.weight",
    "pre_ff_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_proj.weight": "attention.qkv_linear.wq.weight",
    "self_attn.k_proj.weight": "attention.qkv_linear.wk.weight",
    "self_attn.v_proj.weight": "attention.qkv_linear.wv.weight",
    "self_attn.o_proj.weight": "attention.wo.weight",
    "feed_forward.gate_up_proj.weight": "feed_forward.gate_up.weight",
    "feed_forward.down_proj.weight": "feed_forward.w2.weight",
}
_FF_ADAPTER = re.compile(r"^feed_forward\.gate_up_proj_adapter_list\.(\d+)\.([01])\.")
_QKV_ADAPTER = re.compile(r"^self_attn\.linear_([qkv])_adapter_list\.(\d+)\.([01])\.")
_PART = {"0": "down", "1": "up"}
_HF_PART = {v: k for k, v in _PART.items()}
_HF_LAYER = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_TT_LAYER = re.compile(r"^layers\.(\d+)\.(.+)$")
_TT_BLOCK = re.compile(r"^shared_blocks\.(\d+)\.(.+)$")


def _block_name_to_tt(name: str) -> str:
    if match := _FF_ADAPTER.match(name):
        return f"feed_forward.adapters.{match[1]}.{_PART[match[2]]}.weight"
    if match := _QKV_ADAPTER.match(name):
        return f"attention.{match[1]}_adapters.{match[2]}.{_PART[match[3]]}.weight"
    return _BLOCK[name]


def _block_name_to_hf(name: str) -> str:
    parts = name.split(".")
    if parts[:2] == ["feed_forward", "adapters"]:
        _, _, i, part, _ = parts
        return f"feed_forward.gate_up_proj_adapter_list.{i}.{_HF_PART[part]}.weight"
    if parts[1].endswith("_adapters"):
        _, adapters, i, part, _ = parts
        kind = adapters[0]
        return f"self_attn.linear_{kind}_adapter_list.{i}.{_HF_PART[part]}.weight"
    return {v: k for k, v in _BLOCK.items()}[name]


class Zamba2StateDictAdapter(StateDictAdapter):
    def __init__(self, model_config: Zamba2Model.Config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        # For each layer, its shared block id, or None.
        self._blocks = [
            getattr(layer, "block_id", None)
            # pyrefly: ignore [missing-attribute]
            for layer in model_config.layers
        ]
        # The layer under which HF saves each shared block.
        self._owner = {}
        for i, block_id in enumerate(self._blocks):
            if block_id is not None:
                self._owner.setdefault(block_id, i)

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if to_quantized_layout:
            raise ValueError("Zamba2 does not support quantized HF checkpoints.")
        root = {tt: hf for hf, tt in _ROOT.items()}
        mamba = {tt: hf for hf, tt in _MAMBA_LAYER.items()}
        logical = self._native_fused_linears_to_hf(state_dict)
        out = {}
        for key, value in logical.items():
            if key == "lm_head.weight":
                continue  # Tied: HF saves it once, as the embedding.
            if match := _TT_BLOCK.match(key):
                prefix = (
                    f"model.layers.{self._owner[int(match[1])]}.shared_transformer."
                )
                out[prefix + _block_name_to_hf(match[2])] = value
            elif match := _TT_LAYER.match(key):
                i, name = int(match[1]), match[2]
                if name == "linear.weight":
                    out[f"model.layers.{i}.linear.weight"] = value
                    continue
                inner = "" if self._blocks[i] is None else "mamba_decoder."
                out[f"model.layers.{i}.{inner}{mamba[name]}"] = value
            else:
                out[root[key]] = value
        return out

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if is_quantized_layout:
            raise ValueError("Zamba2 does not support quantized HF checkpoints.")
        out = {}
        for key, value in hf_state_dict.items():
            match = _HF_LAYER.match(key)
            if match is None:
                out[_ROOT[key]] = value
                continue
            i, name = int(match[1]), match[2]
            if name.startswith("shared_transformer."):
                name = name.removeprefix("shared_transformer.")
                prefix = f"shared_blocks.{self._blocks[i]}."
                out[prefix + _block_name_to_tt(name)] = value
            elif name == "linear.weight":
                out[f"layers.{i}.linear.weight"] = value
            else:
                name = name.removeprefix("mamba_decoder.")
                out[f"layers.{i}.{_MAMBA_LAYER[name]}"] = value
        if "tok_embeddings.weight" in out:
            out.setdefault("lm_head.weight", out["tok_embeddings.weight"])
        return self._native_fused_linears_from_hf(out)
