# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF FalconH1ForCausalLM <-> TorchTitan names.

The rotary embedding is HF's rotate-half one, so Q and K rows are not permuted.
"""

from __future__ import annotations

import re
from typing import Any, TYPE_CHECKING

from torchtitan.models.base.state_dict_adapter import StateDictAdapter

if TYPE_CHECKING:
    from .model import FalconH1Model

_ROOT = {
    "model.embed_tokens.weight": "tok_embeddings.weight",
    "model.final_layernorm.weight": "norm.weight",
    "lm_head.weight": "lm_head.weight",
}
_LAYER = {
    "input_layernorm.weight": "attention_norm.weight",
    "pre_ff_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_proj.weight": "attention.qkv_linear.wq.weight",
    "self_attn.k_proj.weight": "attention.qkv_linear.wk.weight",
    "self_attn.v_proj.weight": "attention.qkv_linear.wv.weight",
    "self_attn.o_proj.weight": "attention.wo.weight",
    "feed_forward.gate_proj.weight": "feed_forward.w1.weight",
    "feed_forward.up_proj.weight": "feed_forward.w3.weight",
    "feed_forward.down_proj.weight": "feed_forward.w2.weight",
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
_HF_LAYER = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_TT_LAYER = re.compile(r"^layers\.(\d+)\.(.+)$")


class FalconH1StateDictAdapter(StateDictAdapter):
    def __init__(self, model_config: FalconH1Model.Config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        # ``{}`` templates, which the base class uses to build the shard index.
        self.from_hf_map = dict(_ROOT) | {
            f"model.layers.{{}}.{hf}": f"layers.{{}}.{tt}" for hf, tt in _LAYER.items()
        }

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if to_quantized_layout:
            raise ValueError("Falcon-H1 does not support quantized HF checkpoints.")
        root = {tt: hf for hf, tt in _ROOT.items()}
        layer = {tt: hf for hf, tt in _LAYER.items()}
        out = {}
        for key, value in self._native_fused_linears_to_hf(state_dict).items():
            # pyrefly: ignore [missing-attribute]
            if key == "lm_head.weight" and self.model_config.enable_weight_tying:
                continue
            if match := _TT_LAYER.match(key):
                out[f"model.layers.{match[1]}.{layer[match[2]]}"] = value
            else:
                out[root[key]] = value
        return out

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if is_quantized_layout:
            raise ValueError("Falcon-H1 does not support quantized HF checkpoints.")
        out = {}
        for key, value in hf_state_dict.items():
            if match := _HF_LAYER.match(key):
                out[f"layers.{match[1]}.{_LAYER[match[2]]}"] = value
            else:
                out[_ROOT[key]] = value
        # pyrefly: ignore [missing-attribute]
        if self.model_config.enable_weight_tying:
            out.setdefault("lm_head.weight", out["tok_embeddings.weight"])
        return self._native_fused_linears_from_hf(out)
