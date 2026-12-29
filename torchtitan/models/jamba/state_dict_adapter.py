# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF JambaForCausalLM <-> TorchTitan names."""

from __future__ import annotations

import re
from typing import Any, TYPE_CHECKING

from torchtitan.models.base.state_dict_adapter import StateDictAdapter
from torchtitan.models.common.hf_dtype_moe import ExpertStateDictAdapter

if TYPE_CHECKING:
    from .model import JambaModel

_ROOT = {
    "model.embed_tokens.weight": "tok_embeddings.weight",
    "model.final_layernorm.weight": "norm.weight",
    "lm_head.weight": "lm_head.weight",
}
_MLP = {
    "feed_forward.gate_proj.weight": "feed_forward.w1.weight",
    "feed_forward.up_proj.weight": "feed_forward.w3.weight",
    "feed_forward.down_proj.weight": "feed_forward.w2.weight",
    "pre_ff_layernorm.weight": "ffn_norm.weight",
    # MoE layers.
    "feed_forward.router.weight": "feed_forward.router.gate.weight",
}
_ATTENTION = {
    "input_layernorm.weight": "attention_norm.weight",
    "self_attn.q_proj.weight": "attention.qkv_linear.wq.weight",
    "self_attn.k_proj.weight": "attention.qkv_linear.wk.weight",
    "self_attn.v_proj.weight": "attention.qkv_linear.wv.weight",
    "self_attn.o_proj.weight": "attention.wo.weight",
    **_MLP,
}
_MAMBA = {
    "input_layernorm.weight": "mamba_norm.weight",
    **{
        f"mamba.{name}": f"mamba.{name}"
        for name in (
            "A_log",
            "D",
            "in_proj.weight",
            "conv1d.weight",
            "conv1d.bias",
            "x_proj.weight",
            "dt_proj.weight",
            "dt_proj.bias",
            "out_proj.weight",
        )
    },
    "mamba.dt_layernorm.weight": "mamba.dt_norm.weight",
    "mamba.b_layernorm.weight": "mamba.b_norm.weight",
    "mamba.c_layernorm.weight": "mamba.c_norm.weight",
    **_MLP,
}
_LAYER = re.compile(r"^(?:model\.)?layers\.(\d+)\.(.+)$")


class JambaStateDictAdapter(StateDictAdapter):
    def __init__(self, model_config: JambaModel.Config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        self.experts = ExpertStateDictAdapter(
            model_config, ("gate_proj", "up_proj", "down_proj")
        )

    def _layer_map(self, index: int) -> dict[str, str]:
        # pyrefly: ignore [missing-attribute]
        layer = self.model_config.layers[index]
        return _ATTENTION if hasattr(layer, "attention") else _MAMBA

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if to_quantized_layout:
            raise ValueError("Jamba does not support quantized HF checkpoints.")
        root = {tt: hf for hf, tt in _ROOT.items()}
        state_dict = self._native_fused_linears_to_hf(
            state_dict, split_routed_experts=True
        )
        experts = {
            k: state_dict.pop(k)
            for k in list(state_dict)
            if self.experts.is_native_expert_key(k)
        }
        out = self.experts.to_hf(experts)
        for key, value in state_dict.items():
            # pyrefly: ignore [missing-attribute]
            if key == "lm_head.weight" and self.model_config.enable_weight_tying:
                continue
            if match := _LAYER.match(key):
                index, name = int(match[1]), match[2]
                names = {tt: hf for hf, tt in self._layer_map(index).items()}
                out[f"model.layers.{index}.{names[name]}"] = value
            else:
                out[root[key]] = value
        return out

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if is_quantized_layout:
            raise ValueError("Jamba does not support quantized HF checkpoints.")
        hf_state_dict = dict(hf_state_dict)
        experts = {
            k: hf_state_dict.pop(k)
            for k in list(hf_state_dict)
            if self.experts.is_hf_expert_key(k)
        }
        out = self.experts.from_hf(experts)
        for key, value in hf_state_dict.items():
            if match := _LAYER.match(key):
                index, name = int(match[1]), match[2]
                out[f"layers.{index}.{self._layer_map(index)[name]}"] = value
            else:
                out[_ROOT[key]] = value
        # pyrefly: ignore [missing-attribute]
        if self.model_config.enable_weight_tying:
            out.setdefault("lm_head.weight", out["tok_embeddings.weight"])
        return self._native_fused_linears_from_hf(out, fuse_routed_experts=True)
