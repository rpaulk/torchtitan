# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF Llama 4 <-> TorchTitan names.

The released checkpoint is ``Llama4ForConditionalGeneration``: the text model is
``language_model.*``, beside ``vision_model.*`` and ``multi_modal_projector.*``.
Experts are stacked: ``gate_up_proj`` [E, D, 2F] is ``w13.weight`` [E, 2, F, D] and
``down_proj`` [E, F, D] is ``w2.weight`` [E, D, F]. Q and K rows are not permuted.

The text model skips the vision weights on load, and an export copies them
unchanged from the HF checkpoint the run started from.
"""

from __future__ import annotations

import glob
import logging
import os
import re
from typing import Any, TYPE_CHECKING

import torch
from safetensors import safe_open

from torchtitan.models.base.state_dict_adapter import StateDictAdapter
from torchtitan.models.common.rope import ComplexRoPE

if TYPE_CHECKING:
    from .model import Llama4Model, Llama4MultimodalModel

logger = logging.getLogger(__name__)

_TEXT = "language_model."
_VISION_PREFIXES = ("vision_model.", "multi_modal_projector.")
_EXPERTS = "feed_forward.experts."
_W13 = "feed_forward.routed_experts.w13.weight"
_W2 = "feed_forward.routed_experts.w2.weight"

_TEXT_MAP = {
    "model.embed_tokens.weight": "tok_embeddings.weight",
    "model.norm.weight": "norm.weight",
    "lm_head.weight": "lm_head.weight",
} | {
    f"model.layers.{{}}.{hf}.weight": f"layers.{{}}.{tt}.weight"
    for hf, tt in (
        ("self_attn.q_proj", "attention.qkv_linear.wq"),
        ("self_attn.k_proj", "attention.qkv_linear.wk"),
        ("self_attn.v_proj", "attention.qkv_linear.wv"),
        ("self_attn.o_proj", "attention.wo"),
        ("input_layernorm", "attention_norm"),
        ("post_attention_layernorm", "ffn_norm"),
        ("feed_forward.router", "feed_forward.router.gate"),
        ("feed_forward.shared_expert.gate_proj", "feed_forward.shared_experts.w1"),
        ("feed_forward.shared_expert.up_proj", "feed_forward.shared_experts.w3"),
        ("feed_forward.shared_expert.down_proj", "feed_forward.shared_experts.w2"),
        # Dense layers (Maverick).
        ("feed_forward.gate_proj", "feed_forward.w1"),
        ("feed_forward.up_proj", "feed_forward.w3"),
        ("feed_forward.down_proj", "feed_forward.w2"),
    )
}


def _vision_map() -> dict[str, str]:
    """HF name -> native name, ``{}`` standing for the vision layer."""
    names = {
        "vision_model.class_embedding": "class_embedding",
        "vision_model.positional_embedding_vlm": "positional_embedding",
        "vision_model.patch_embedding.linear.weight": "patch_embedding.weight",
        "vision_model.vision_adapter.mlp.fc1.weight": "adapter_fc1.weight",
        "vision_model.vision_adapter.mlp.fc2.weight": "adapter_fc2.weight",
        "multi_modal_projector.linear_1.weight": "projector.weight",
    }
    for param in ("weight", "bias"):
        for hf, tt in (("layernorm_pre", "pre_norm"), ("layernorm_post", "post_norm")):
            names[f"vision_model.{hf}.{param}"] = f"{tt}.{param}"
        for hf, tt in (
            ("self_attn.q_proj", "attention.wq"),
            ("self_attn.k_proj", "attention.wk"),
            ("self_attn.v_proj", "attention.wv"),
            ("self_attn.o_proj", "attention.wo"),
            ("mlp.fc1", "fc1"),
            ("mlp.fc2", "fc2"),
            ("input_layernorm", "attention_norm"),
            ("post_attention_layernorm", "ffn_norm"),
        ):
            names[f"vision_model.model.layers.{{}}.{hf}.{param}"] = (
                f"layers.{{}}.{tt}.{param}"
            )
    return {hf: "vision_encoder." + tt for hf, tt in names.items()}


def _rename(key: str, names: dict[str, str]) -> str:
    match = re.search(r"(?<=layers\.)\d+", key)
    if match is None:
        return names[key]
    abstract = key[: match.start()] + "{}" + key[match.end() :]
    return names[abstract].format(match.group(0))


class Llama4StateDictAdapter(StateDictAdapter):
    """The text model."""

    def __init__(self, model_config: Llama4Model.Config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        self.from_hf_map = dict(_TEXT_MAP)
        self.to_hf_map = {tt: hf for hf, tt in _TEXT_MAP.items()}

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if to_quantized_layout:
            raise ValueError("Llama 4 has no quantized HF layout")
        out = {}
        for key, value in self._native_fused_linears_to_hf(state_dict).items():
            if key.startswith("vision_encoder."):
                continue
            prefix = key.split("feed_forward.")[0]
            if key.endswith(_W13):
                out[f"{_TEXT}model.{prefix}{_EXPERTS}gate_up_proj"] = (
                    value.permute(0, 3, 1, 2).flatten(2).contiguous()
                )
            elif key.endswith(_W2):
                out[f"{_TEXT}model.{prefix}{_EXPERTS}down_proj"] = (
                    value.transpose(1, 2).contiguous()
                )
            else:
                hf = _rename(key, self.to_hf_map)
                out[_TEXT + hf] = value
        return out

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if is_quantized_layout:
            raise ValueError("Llama 4 has no quantized HF layout")
        self._validate_hf_rope_config(ComplexRoPE.Config)
        out = {}
        for key, value in hf_state_dict.items():
            if key.startswith(_VISION_PREFIXES):
                continue
            key = key.removeprefix(_TEXT)
            prefix = key.split(_EXPERTS)[0].removeprefix("model.")
            if key.endswith(_EXPERTS + "gate_up_proj"):
                out[prefix + _W13] = (
                    value.unflatten(2, (2, value.shape[2] // 2))
                    .permute(0, 2, 3, 1)
                    .contiguous()
                )
            elif key.endswith(_EXPERTS + "down_proj"):
                out[prefix + _W2] = value.transpose(1, 2).contiguous()
            else:
                out[_rename(key, self.from_hf_map)] = value
        return self._native_fused_linears_from_hf(out)

    def to_hf_export(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        out = self.to_hf(state_dict)
        vision = self._source_vision_weights()
        out.update(vision)
        if self.fqn_to_index_mapping is not None:
            # A save drops tensors the shard index does not list.
            last = max(self.fqn_to_index_mapping.values())
            for key in vision:
                self.fqn_to_index_mapping.setdefault(key, last)
        return out

    def _source_vision_weights(self) -> dict[str, torch.Tensor]:
        path = self.export_source_path
        vision: dict[str, torch.Tensor] = {}
        if path is not None and os.path.isdir(path):
            for file in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
                with safe_open(file, framework="pt") as f:
                    for key in f.keys():
                        if key.startswith(_VISION_PREFIXES):
                            vision[key] = f.get_tensor(key)
        if not vision:
            logger.warning(
                "The HF export holds text weights only and cannot take images: no "
                f"vision weights in the HF checkpoint the run started from ({path})."
            )
        return vision


class Llama4MultimodalStateDictAdapter(Llama4StateDictAdapter):
    def __init__(
        self, model_config: Llama4MultimodalModel.Config, hf_assets_path: str | None
    ):
        super().__init__(model_config, hf_assets_path)
        self.vision_from_hf = _vision_map()
        self.vision_to_hf = {tt: hf for hf, tt in self.vision_from_hf.items()}

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        out = super().to_hf(state_dict, to_quantized_layout=to_quantized_layout)
        for key, value in state_dict.items():
            if key.startswith("vision_encoder."):
                out[_rename(key, self.vision_to_hf)] = value
        return out

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        out = super().from_hf(hf_state_dict, is_quantized_layout=is_quantized_layout)
        for key, value in hf_state_dict.items():
            if key.startswith(_VISION_PREFIXES):
                out[_rename(key, self.vision_from_hf)] = value
        return out

    def to_hf_export(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        return self.to_hf(state_dict)
