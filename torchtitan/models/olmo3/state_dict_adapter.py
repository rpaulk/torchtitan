# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF OLMo 3 <-> TorchTitan names, reusing Llama 3's Q/K row permutation."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from torchtitan.models.llama3.state_dict_adapter import Llama3StateDictAdapter

if TYPE_CHECKING:
    from .model import Olmo3Model


class Olmo3StateDictAdapter(Llama3StateDictAdapter):
    def __init__(self, model_config: Olmo3Model.Config, hf_assets_path: str | None):
        # pyrefly: ignore [bad-argument-type]
        super().__init__(model_config, hf_assets_path)
        for name in (
            "model.layers.{}.input_layernorm.weight",
            "model.layers.{}.post_attention_layernorm.weight",
        ):
            del self.from_hf_map[name]
        self.from_hf_map.update(
            {
                "model.layers.{}.post_attention_layernorm.weight": "layers.{}.attention_norm.weight",
                "model.layers.{}.post_feedforward_layernorm.weight": "layers.{}.ffn_norm.weight",
                "model.layers.{}.self_attn.q_norm.weight": "layers.{}.attention.q_norm_all.weight",
                "model.layers.{}.self_attn.k_norm.weight": "layers.{}.attention.k_norm_all.weight",
            }
        )

    def _heads(self) -> tuple[int, int]:
        # pyrefly: ignore [missing-attribute]
        attn = self.model_config.layers[
            0
        ].attention  # pyrefly: ignore [missing-attribute]
        return attn.n_heads, attn.n_kv_heads or attn.n_heads

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        n_heads, n_kv_heads = self._heads()
        # The QK norm weights index the same rows as q_proj/k_proj, so permute alike.
        hf_state_dict = dict(hf_state_dict)
        for key, value in hf_state_dict.items():
            for suffix, heads in (
                (".q_norm.weight", n_heads),
                (".k_norm.weight", n_kv_heads),
            ):
                if key.endswith(suffix):
                    hf_state_dict[key] = self._reverse_permute(
                        value.unsqueeze(1), heads
                    ).squeeze(1)
        return super().from_hf(hf_state_dict, is_quantized_layout=is_quantized_layout)

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        n_heads, n_kv_heads = self._heads()
        out = super().to_hf(state_dict, to_quantized_layout=to_quantized_layout)
        for key, value in out.items():
            for suffix, heads in (
                (".q_norm.weight", n_heads),
                (".k_norm.weight", n_kv_heads),
            ):
                if key.endswith(suffix):
                    out[key] = self._permute(value.unsqueeze(1), heads).squeeze(1)
        return out
