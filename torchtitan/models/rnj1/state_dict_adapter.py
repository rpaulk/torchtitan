# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF Gemma 3 text <-> TorchTitan names, for Rnj-1.

The checkpoints tie the head to the embedding, so they hold no ``lm_head.weight``.
"""

from __future__ import annotations

import re
from typing import Any

from torchtitan.models.base.state_dict_adapter import StateDictAdapter
from torchtitan.models.common.rope import CosSinRoPE

_LAYER_NAMES = {
    "self_attn.q_proj": "attention.qkv_linear.wq",
    "self_attn.k_proj": "attention.qkv_linear.wk",
    "self_attn.v_proj": "attention.qkv_linear.wv",
    "self_attn.o_proj": "attention.wo",
    "self_attn.q_norm": "attention.q_norm",
    "self_attn.k_norm": "attention.k_norm",
    "mlp.gate_proj": "feed_forward.w1",
    "mlp.up_proj": "feed_forward.w3",
    "mlp.down_proj": "feed_forward.w2",
    "input_layernorm": "attention_norm",
    "post_attention_layernorm": "post_attention_norm",
    "pre_feedforward_layernorm": "ffn_norm",
    "post_feedforward_layernorm": "post_ffn_norm",
}
_NATIVE_NAMES = {native: hf for hf, native in _LAYER_NAMES.items()}
_TOP_NAMES = {
    "model.embed_tokens.weight": "tok_embeddings.weight",
    "model.norm.weight": "norm.weight",
}


class Rnj1StateDictAdapter(StateDictAdapter):
    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if is_quantized_layout:
            raise ValueError("Rnj-1 does not load quantized HF checkpoints.")
        self._validate_hf_rope_config(CosSinRoPE.Config)
        state_dict = {}
        for key, value in hf_state_dict.items():
            if match := re.fullmatch(r"model\.layers\.(\d+)\.(.+)\.weight", key):
                layer, name = match.groups()
                state_dict[f"layers.{layer}.{_LAYER_NAMES[name]}.weight"] = value
            else:
                state_dict[_TOP_NAMES[key]] = value
        state_dict["lm_head.weight"] = state_dict["tok_embeddings.weight"]
        return self._native_fused_linears_from_hf(state_dict)

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if to_quantized_layout:
            raise ValueError("Rnj-1 does not export quantized HF checkpoints.")
        top = {native: hf for hf, native in _TOP_NAMES.items()}
        out = {}
        for key, value in self._native_fused_linears_to_hf(state_dict).items():
            if match := re.fullmatch(r"layers\.(\d+)\.(.+)\.weight", key):
                layer, name = match.groups()
                out[f"model.layers.{layer}.{_NATIVE_NAMES[name]}.weight"] = value
            elif key != "lm_head.weight":
                out[top[key]] = value
        return out
