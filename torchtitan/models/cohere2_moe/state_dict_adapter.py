# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF Cohere2 MoE <-> TorchTitan names.

The released checkpoint is ``Cohere2VisionForConditionalGeneration``: the text
model is ``model.language_model.*`` plus ``lm_head.weight`` (absent when tied),
and each expert is stored on its own as ``experts.{e}.{gate,up,down}_proj``.
The vision tower and projector are skipped; an export holds text weights only.

``from_hf`` also takes the stacked ``experts.gate_up_proj`` [E, 2F, D] and
``experts.down_proj`` [E, D, F] of an in-memory transformers ``state_dict()``.

Q/K rows are not permuted: HF already rotates interleaved pairs, as ComplexRoPE
does.
"""

from __future__ import annotations

import re
from typing import Any, TYPE_CHECKING

from torchtitan.models.common.rope import ComplexRoPE
from torchtitan.models.qwen3.state_dict_adapter import Qwen3StateDictAdapter

if TYPE_CHECKING:
    from .model import Cohere2MoEModel

HF_TEXT = "model.language_model."
_PREFIX = "model.layers.{}."
_STACKED_EXPERTS = re.compile(r"(.*\.mlp\.experts)\.(gate_up_proj|down_proj)")


class Cohere2MoEStateDictAdapter(Qwen3StateDictAdapter):
    """Qwen3's expert split/stack (DTensor-aware) with Cohere2 MoE's names.

    Qwen3's map is used with ``model.language_model.`` shortened to ``model.``.
    """

    def __init__(
        self, model_config: Cohere2MoEModel.Config, hf_assets_path: str | None
    ):
        # pyrefly: ignore [bad-argument-type]
        super().__init__(model_config, hf_assets_path)
        # One norm per block, and no QK norm.
        for hf in (
            "post_attention_layernorm",
            "self_attn.q_norm",
            "self_attn.k_norm",
        ):
            del self.from_hf_map[_PREFIX + hf + ".weight"]
        for hf, tt in (("gate_proj", "w1"), ("up_proj", "w3"), ("down_proj", "w2")):
            self.from_hf_map[
                _PREFIX + f"mlp.shared_experts.{hf}.weight"
            ] = f"layers.{{}}.feed_forward.shared_experts.{tt}.weight"
        # Only present with ``attention_bias``.
        for hf, tt in (
            ("q_proj", "qkv_linear.wq"),
            ("k_proj", "qkv_linear.wk"),
            ("v_proj", "qkv_linear.wv"),
            ("o_proj", "wo"),
        ):
            self.from_hf_map[
                _PREFIX + f"self_attn.{hf}.bias"
            ] = f"layers.{{}}.attention.{tt}.bias"
        if self.fqn_to_index_mapping is not None:
            # Text-only export: keep the released shard of each text tensor.
            self.fqn_to_index_mapping = {
                k: v
                for k, v in self.fqn_to_index_mapping.items()
                if k.startswith(HF_TEXT) or k == "lm_head.weight"
            }

    def _validate_hf_rope_config(self, expected_rope_cls: type) -> None:
        del expected_rope_cls  # Qwen3 rotates with CosSinRoPE; Cohere2 does not.
        super()._validate_hf_rope_config(ComplexRoPE.Config)

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        out = super().to_hf(state_dict, to_quantized_layout=to_quantized_layout)
        return {
            (HF_TEXT + k.removeprefix("model.") if k.startswith("model.") else k): v
            for k, v in out.items()
        }

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        text: dict[str, Any] = {}
        for key, value in hf_state_dict.items():
            if key.startswith(HF_TEXT):
                key = "model." + key.removeprefix(HF_TEXT)
            elif key != "lm_head.weight":
                continue  # vision tower and projector
            stacked = _STACKED_EXPERTS.fullmatch(key)
            if stacked is None:
                text[key] = value
                continue
            prefix, name = stacked.groups()
            for e, expert in enumerate(value.unbind(0)):
                if name == "down_proj":
                    text[f"{prefix}.{e}.down_proj.weight"] = expert
                else:
                    gate, up = expert.chunk(2, dim=0)
                    text[f"{prefix}.{e}.gate_proj.weight"] = gate
                    text[f"{prefix}.{e}.up_proj.weight"] = up
        return super().from_hf(text, is_quantized_layout=is_quantized_layout)
