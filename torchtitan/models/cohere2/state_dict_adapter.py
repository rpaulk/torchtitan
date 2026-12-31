# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF Cohere2 <-> TorchTitan names.

Cohere2 already rotates interleaved pairs, as ComplexRoPE does, so Q/K rows are
not permuted.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from torchtitan.models.llama3.state_dict_adapter import Llama3StateDictAdapter

if TYPE_CHECKING:
    from .model import Cohere2Model

_PREFIX = "model.layers.{}."


class Cohere2StateDictAdapter(Llama3StateDictAdapter):
    def __init__(self, model_config: Cohere2Model.Config, hf_assets_path: str | None):
        # pyrefly: ignore [bad-argument-type]
        super().__init__(model_config, hf_assets_path)
        del self.from_hf_map[_PREFIX + "post_attention_layernorm.weight"]
        # Only present with ``attention_bias``.
        self.from_hf_map.update(
            {
                _PREFIX + f"self_attn.{hf}.bias": "layers.{}." + f"attention.{tt}.bias"
                for hf, tt in (
                    ("q_proj", "qkv_linear.wq"),
                    ("k_proj", "qkv_linear.wk"),
                    ("v_proj", "qkv_linear.wv"),
                    ("o_proj", "wo"),
                )
            }
        )

    # pyrefly: ignore [bad-override]
    def _permute(self, w: Any, n_heads_arg: int) -> Any:
        return w

    # pyrefly: ignore [bad-override]
    def _reverse_permute(self, w: Any, n_heads_arg: int) -> Any:
        return w
