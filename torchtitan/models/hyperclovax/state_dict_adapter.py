# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF HyperCLOVAX <-> TorchTitan names: Llama's plus the two post-norms.

The multimodal 32B nests the decoder under ``model.language_model.``. Its
released files name the projector ``model.vision_projector``, which HF renames
to ``model.projector`` on load; both are read and the released name is written.
A text-only model drops the tower and projector.
"""

from __future__ import annotations

import re
from typing import Any

from torchtitan.models.base.state_dict_adapter import StateDictAdapter
from torchtitan.models.exaone4.vision_state_dict import (
    PREFIX,
    vision_from_hf,
    vision_to_hf,
)

_LAYER_NAMES = {
    "self_attn.q_proj.weight": "attention.qkv_linear.wq.weight",
    "self_attn.k_proj.weight": "attention.qkv_linear.wk.weight",
    "self_attn.v_proj.weight": "attention.qkv_linear.wv.weight",
    "self_attn.o_proj.weight": "attention.wo.weight",
    "mlp.gate_proj.weight": "feed_forward.w1.weight",
    "mlp.up_proj.weight": "feed_forward.w3.weight",
    "mlp.down_proj.weight": "feed_forward.w2.weight",
    "input_layernorm.weight": "attention_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "post_norm1.weight": "attention_post_norm.weight",
    "post_norm2.weight": "ffn_post_norm.weight",
}
_ROOT_NAMES = {
    "model.embed_tokens.weight": "tok_embeddings.weight",
    "model.norm.weight": "norm.weight",
    "lm_head.weight": "lm_head.weight",
}


_TOWER = "model.vision_model."
_PROJECTORS = ("model.vision_projector.", "model.projector.")


def _rename(key: str, root: dict, layer: dict, src: str, dst: str) -> str:
    if key in root:
        return root[key]
    match = re.fullmatch(re.escape(src) + r"(\d+)\.(.+)", key)
    if match is None or match[2] not in layer:
        raise KeyError(f"Unknown HyperCLOVAX weight: {key}")
    return f"{dst}{match[1]}.{layer[match[2]]}"


class HyperCLOVAXStateDictAdapter(StateDictAdapter):
    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if to_quantized_layout:
            raise ValueError("HyperCLOVAX does not support quantized HF checkpoints.")
        root = {v: k for k, v in _ROOT_NAMES.items()}
        layer = {v: k for k, v in _LAYER_NAMES.items()}
        # pyrefly: ignore [missing-attribute]
        tied = self.model_config.enable_weight_tying
        # pyrefly: ignore [missing-attribute]
        nested = self.model_config.multimodal
        native = self._native_fused_linears_to_hf(state_dict)
        tower = {k: native.pop(k) for k in list(native) if k.startswith(PREFIX)}
        out = {}
        for leaf in ("weight", "bias"):
            if (key := f"{PREFIX}projector.{leaf}") in tower:
                out[_PROJECTORS[0] + leaf] = tower.pop(key)
        if tower:
            # pyrefly: ignore [missing-attribute]
            config = self.model_config.vision_encoder
            out |= {_TOWER + k: v for k, v in vision_to_hf(tower, config).items()}
        for key, value in native.items():
            if tied and key == "lm_head.weight":
                continue
            name = _rename(key, root, layer, "layers.", "model.layers.")
            if nested and name.startswith("model."):
                name = "model.language_model." + name.removeprefix("model.")
            out[name] = value
        return out

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if is_quantized_layout:
            raise ValueError("HyperCLOVAX does not support quantized HF checkpoints.")
        tower_config = getattr(self.model_config, "vision_encoder", None)
        out = {}
        for key, value in hf_state_dict.items():
            if key.startswith((_TOWER, *_PROJECTORS)):
                if tower_config is None:
                    continue
                if key.startswith(_TOWER):
                    name = key.removeprefix(_TOWER)
                    out.update(vision_from_hf(name, value, tower_config))
                else:
                    out[f"{PREFIX}projector.{key.rsplit('.', 1)[1]}"] = value
                continue
            key = key.replace("model.language_model.", "model.")
            name = _rename(key, _ROOT_NAMES, _LAYER_NAMES, "model.layers.", "layers.")
            out[name] = value
        # pyrefly: ignore [missing-attribute]
        if self.model_config.enable_weight_tying:
            out.setdefault("lm_head.weight", out["tok_embeddings.weight"])
        return self._native_fused_linears_from_hf(out)
