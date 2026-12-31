# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF AFMoE <-> TorchTitan names.

The released checkpoints store each expert on its own as
``experts.{e}.{gate,up,down}_proj``; an export keeps that layout, which both
transformers and the repos' remote code load. ``from_hf`` also takes the stacked
``experts.gate_up_proj`` [E, 2F, D] and ``experts.down_proj`` [E, D, F] of an
in-memory transformers ``state_dict()``. ``expert_bias``, the routing bias, is a
checkpoint weight.

RoPE rotates halves, as in HF, so Q and K need no row permutation.
"""

from __future__ import annotations

import re
from typing import Any, TYPE_CHECKING

from torchtitan.models.qwen3.state_dict_adapter import Qwen3StateDictAdapter

if TYPE_CHECKING:
    from .trinity import AFMoEModel

_PREFIX = "model.layers.{}."
_STACKED_EXPERTS = re.compile(r"(.*\.mlp\.experts)\.(gate_up_proj|down_proj)")


class AFMoEStateDictAdapter(Qwen3StateDictAdapter):
    """Qwen3's expert split/stack (DTensor-aware) with AFMoE's names."""

    def __init__(self, model_config: AFMoEModel.Config, hf_assets_path: str | None):
        # pyrefly: ignore [bad-argument-type]
        super().__init__(model_config, hf_assets_path)
        del self.from_hf_map[_PREFIX + "mlp.gate.weight"]
        for hf, tt in (
            ("self_attn.gate_proj", "attention.gate_proj"),
            ("post_attention_layernorm", "attention_out_norm"),
            ("pre_mlp_layernorm", "ffn_norm"),
            ("post_mlp_layernorm", "ffn_out_norm"),
            ("mlp.router.gate", "feed_forward.router.gate"),
            ("mlp.shared_experts.gate_proj", "feed_forward.shared_experts.w1"),
            ("mlp.shared_experts.up_proj", "feed_forward.shared_experts.w3"),
            ("mlp.shared_experts.down_proj", "feed_forward.shared_experts.w2"),
        ):
            self.from_hf_map[_PREFIX + hf + ".weight"] = f"layers.{{}}.{tt}.weight"
        self.from_hf_map[
            _PREFIX + "mlp.expert_bias"
        ] = "layers.{}.feed_forward.expert_bias_E"

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        split: dict[str, Any] = {}
        for key, value in hf_state_dict.items():
            stacked = _STACKED_EXPERTS.fullmatch(key)
            if stacked is None:
                split[key] = value
                continue
            prefix, name = stacked.groups()
            for e, expert in enumerate(value.unbind(0)):
                if name == "down_proj":
                    split[f"{prefix}.{e}.down_proj.weight"] = expert
                else:
                    gate, up = expert.chunk(2, dim=0)
                    split[f"{prefix}.{e}.gate_proj.weight"] = gate
                    split[f"{prefix}.{e}.up_proj.weight"] = up
        return super().from_hf(split, is_quantized_layout=is_quantized_layout)
