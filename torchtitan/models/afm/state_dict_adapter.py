# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF Arcee <-> TorchTitan names.

RoPE rotates halves, as in HF, so Q and K need no row permutation.
"""

from __future__ import annotations

import re
from typing import Any

from torchtitan.models.base.state_dict_adapter import StateDictAdapter

_HF_LAYER = "model.layers.{}."
_LAYER_NAMES = {
    "self_attn.q_proj.weight": "attention.qkv_linear.wq.weight",
    "self_attn.k_proj.weight": "attention.qkv_linear.wk.weight",
    "self_attn.v_proj.weight": "attention.qkv_linear.wv.weight",
    "self_attn.o_proj.weight": "attention.wo.weight",
    "mlp.up_proj.weight": "feed_forward.w1.weight",
    "mlp.down_proj.weight": "feed_forward.w2.weight",
    "input_layernorm.weight": "attention_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
}
_ROOT_NAMES = {
    "model.embed_tokens.weight": "tok_embeddings.weight",
    "model.norm.weight": "norm.weight",
    "lm_head.weight": "lm_head.weight",
}


def _rename(key: str, root: dict, layer: dict, src: str, dst: str) -> str:
    if key in root:
        return root[key]
    pattern = re.escape(src).replace(r"\{\}", r"(\d+)")
    match = re.fullmatch(pattern + "(.+)", key)
    if match is None or match[2] not in layer:
        raise KeyError(f"Unknown AFM weight: {key}")
    return dst.format(match[1]) + layer[match[2]]


class AFMStateDictAdapter(StateDictAdapter):
    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if to_quantized_layout:
            raise ValueError("AFM does not support quantized HF checkpoints.")
        root = {v: k for k, v in _ROOT_NAMES.items()}
        layer = {v: k for k, v in _LAYER_NAMES.items()}
        # pyrefly: ignore [missing-attribute]
        tied = self.model_config.enable_weight_tying
        return {
            _rename(key, root, layer, "layers.{}.", _HF_LAYER): value
            for key, value in self._native_fused_linears_to_hf(state_dict).items()
            if not (tied and key == "lm_head.weight")
        }

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if is_quantized_layout:
            raise ValueError("AFM does not support quantized HF checkpoints.")
        state_dict = {
            _rename(key, _ROOT_NAMES, _LAYER_NAMES, _HF_LAYER, "layers.{}."): value
            for key, value in hf_state_dict.items()
        }
        # pyrefly: ignore [missing-attribute]
        if self.model_config.enable_weight_tying:
            state_dict.setdefault("lm_head.weight", state_dict["tok_embeddings.weight"])
        return self._native_fused_linears_from_hf(state_dict)
