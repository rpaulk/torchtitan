# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF EXAONE 4 / 4.5 <-> TorchTitan names.

EXAONE 4.5 nests the decoder under ``model.language_model.`` and has a vision
tower under ``model.visual.``. A text-only model drops the tower, so a
checkpoint exported from it is the decoder only. The MTP head (``mtp.``) is
dropped, as HF also ignores it.
"""

from __future__ import annotations

import re
from typing import Any

from torchtitan.models.base.state_dict_adapter import StateDictAdapter

from .vision_state_dict import PREFIX, vision_from_hf, vision_to_hf

_LAYER_NAMES = {
    "self_attn.q_proj.weight": "attention.qkv_linear.wq.weight",
    "self_attn.k_proj.weight": "attention.qkv_linear.wk.weight",
    "self_attn.v_proj.weight": "attention.qkv_linear.wv.weight",
    "self_attn.o_proj.weight": "attention.wo.weight",
    "self_attn.q_norm.weight": "attention.q_norm.weight",
    "self_attn.k_norm.weight": "attention.k_norm.weight",
    "mlp.gate_proj.weight": "feed_forward.w1.weight",
    "mlp.up_proj.weight": "feed_forward.w3.weight",
    "mlp.down_proj.weight": "feed_forward.w2.weight",
    "post_attention_layernorm.weight": "attention_norm.weight",
    "post_feedforward_layernorm.weight": "ffn_norm.weight",
}
_ROOT_NAMES = {
    "embed_tokens.weight": "tok_embeddings.weight",
    "norm.weight": "norm.weight",
}


class Exaone4StateDictAdapter(StateDictAdapter):
    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if to_quantized_layout:
            raise ValueError("EXAONE 4 does not support quantized HF checkpoints.")
        # pyrefly: ignore [missing-attribute]
        prefix = "model.language_model." if self.model_config.multimodal else "model."
        root = {v: prefix + k for k, v in _ROOT_NAMES.items()}
        root["lm_head.weight"] = "lm_head.weight"
        layer = {v: k for k, v in _LAYER_NAMES.items()}
        # pyrefly: ignore [missing-attribute]
        tied = self.model_config.enable_weight_tying
        native = self._native_fused_linears_to_hf(state_dict)
        tower = {k: native.pop(k) for k in list(native) if k.startswith(PREFIX)}
        out = {}
        if tower:
            # pyrefly: ignore [missing-attribute]
            config = self.model_config.vision_encoder
            out = {
                "model.visual." + k: v
                for k, v in vision_to_hf(tower, config).items()
            }
        for key, value in native.items():
            if tied and key == "lm_head.weight":
                continue
            if key in root:
                out[root[key]] = value
                continue
            match = re.fullmatch(r"layers\.(\d+)\.(.+)", key)
            if match is None or match[2] not in layer:
                raise KeyError(f"Unknown EXAONE 4 weight: {key}")
            out[f"{prefix}layers.{match[1]}.{layer[match[2]]}"] = value
        return out

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if is_quantized_layout:
            raise ValueError("EXAONE 4 does not support quantized HF checkpoints.")
        tower_config = getattr(self.model_config, "vision_encoder", None)
        out = {}
        for key, value in hf_state_dict.items():
            if key.startswith("mtp."):
                continue
            if key.startswith("model.visual."):
                if tower_config is not None:
                    name = key.removeprefix("model.visual.")
                    out.update(vision_from_hf(name, value, tower_config))
                continue
            if key == "lm_head.weight":
                out[key] = value
                continue
            name = key.removeprefix("model.").removeprefix("language_model.")
            if name in _ROOT_NAMES:
                out[_ROOT_NAMES[name]] = value
                continue
            match = re.fullmatch(r"layers\.(\d+)\.(.+)", name)
            if match is None or match[2] not in _LAYER_NAMES:
                raise KeyError(f"Unknown EXAONE 4 weight: {key}")
            out[f"layers.{match[1]}.{_LAYER_NAMES[match[2]]}"] = value
        # pyrefly: ignore [missing-attribute]
        if self.model_config.enable_weight_tying:
            out.setdefault("lm_head.weight", out["tok_embeddings.weight"])
        return self._native_fused_linears_from_hf(out)
