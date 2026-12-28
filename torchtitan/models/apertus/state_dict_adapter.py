# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF Apertus <-> TorchTitan names, reusing Llama 3's Q/K row permutation."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from torchtitan.models.llama3.state_dict_adapter import Llama3StateDictAdapter

if TYPE_CHECKING:
    from .model import ApertusModel

_PREFIX = "model.layers.{}."
_QK_NORMS = (".q_norm.weight", ".k_norm.weight")


class ApertusStateDictAdapter(Llama3StateDictAdapter):
    def __init__(self, model_config: ApertusModel.Config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        for name in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
        ):
            del self.from_hf_map[_PREFIX + name]
        self.from_hf_map.update(
            {
                _PREFIX + hf: "layers.{}." + tt
                for hf, tt in (
                    ("attention_layernorm.weight", "attention_norm.weight"),
                    ("feedforward_layernorm.weight", "ffn_norm.weight"),
                    ("self_attn.q_norm.weight", "attention.q_norm.weight"),
                    ("self_attn.k_norm.weight", "attention.k_norm.weight"),
                    ("mlp.up_proj.weight", "feed_forward.w1.weight"),
                    ("mlp.act_fn.alpha_p", "feed_forward.alpha_p"),
                    ("mlp.act_fn.alpha_n", "feed_forward.alpha_n"),
                    ("mlp.act_fn.beta", "feed_forward.beta"),
                    ("mlp.act_fn.eps", "feed_forward.eps"),
                )
            }
        )

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        # The per-head QK norms index head features like q/k rows: permute alike.
        hf_state_dict = {
            key: self._reverse_permute(value.unsqueeze(1), 1).squeeze(1)
            if key.endswith(_QK_NORMS)
            else value
            for key, value in hf_state_dict.items()
        }
        return super().from_hf(hf_state_dict, is_quantized_layout=is_quantized_layout)

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        out = super().to_hf(state_dict, to_quantized_layout=to_quantized_layout)
        return {
            key: self._permute(value.unsqueeze(1), 1).squeeze(1)
            if key.endswith(_QK_NORMS)
            else value
            for key, value in out.items()
        }
