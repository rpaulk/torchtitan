# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF LFM2 <-> TorchTitan names, reusing Llama 3's Q/K row permutation."""

from __future__ import annotations

import re
from typing import Any, TYPE_CHECKING

from torchtitan.models.common.hf_dtype_moe import ExpertStateDictAdapter
from torchtitan.models.common.rope import ComplexRoPE
from torchtitan.models.llama3.state_dict_adapter import Llama3StateDictAdapter

if TYPE_CHECKING:
    from .model import Lfm2Model

_HF_LAYER = "model.layers.{}."
_TT_LAYER = "layers.{}."
_LAYER_NAMES = {
    "self_attn.q_proj.weight": "attention.qkv_linear.wq.weight",
    "self_attn.k_proj.weight": "attention.qkv_linear.wk.weight",
    "self_attn.v_proj.weight": "attention.qkv_linear.wv.weight",
    "self_attn.out_proj.weight": "attention.wo.weight",
    "self_attn.q_layernorm.weight": "attention.q_norm.weight",
    "self_attn.k_layernorm.weight": "attention.k_norm.weight",
    "conv.in_proj.weight": "attention.in_proj.weight",
    "conv.conv.weight": "attention.conv.weight",
    "conv.out_proj.weight": "attention.out_proj.weight",
    "feed_forward.w1.weight": "feed_forward.w1.weight",
    "feed_forward.w3.weight": "feed_forward.w3.weight",
    "feed_forward.w2.weight": "feed_forward.w2.weight",
    # MoE layers.
    "feed_forward.gate.weight": "feed_forward.router.gate.weight",
    "feed_forward.expert_bias": "feed_forward.expert_bias_E",
    "operator_norm.weight": "attention_norm.weight",
    "ffn_norm.weight": "ffn_norm.weight",
}
# Present only with ``conv_bias``.
_LAYER_NAMES.update(
    {
        f"conv.{name}.bias": f"attention.{name}.bias"
        for name in ("in_proj", "conv", "out_proj")
    }
)
_ROOT_NAMES = {
    "model.embed_tokens.weight": "tok_embeddings.weight",
    "model.embedding_norm.weight": "norm.weight",
    "lm_head.weight": "lm_head.weight",
}


class Lfm2StateDictAdapter(Llama3StateDictAdapter):
    def __init__(self, model_config: Lfm2Model.Config, hf_assets_path: str | None):
        # pyrefly: ignore [bad-argument-type]
        super().__init__(model_config, hf_assets_path)
        # pyrefly: ignore [bad-assignment]
        self.from_hf_map = dict(_ROOT_NAMES)
        self.from_hf_map.update(
            {_HF_LAYER + hf: _TT_LAYER + tt for hf, tt in _LAYER_NAMES.items()}
        )
        # HF's Lfm2MoeMLP: w1 is the gate, w3 the up projection.
        self.experts = ExpertStateDictAdapter(model_config, ("w1", "w3", "w2"))

    def _heads(self) -> tuple[int, int] | None:
        """(n_heads, n_kv_heads) of the attention layers (conv layers have none)."""
        # pyrefly: ignore [missing-attribute]
        attention = self.model_config.first_full_attention
        if attention is None:
            return None
        return attention.n_heads, attention.n_kv_heads or attention.n_heads

    def _permute_head_tensors(self, key: str, value: Any, *, to_hf: bool) -> Any:
        """Q/K rows and the per-head QK norms index head features: permute alike."""
        heads = self._heads()
        convert = self._permute if to_hf else self._reverse_permute
        for suffix, is_kv, is_norm in (
            ("wq.weight" if to_hf else "q_proj.weight", False, False),
            ("wk.weight" if to_hf else "k_proj.weight", True, False),
            ("q_norm.weight" if to_hf else "q_layernorm.weight", False, True),
            ("k_norm.weight" if to_hf else "k_layernorm.weight", True, True),
        ):
            if key.endswith(suffix):
                assert heads is not None
                if is_norm:
                    return convert(value.unsqueeze(1), 1).squeeze(1)
                return convert(value, heads[is_kv])
        return value

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if is_quantized_layout:
            raise ValueError("LFM2 does not load quantized HF checkpoints.")
        # pyrefly: ignore [missing-attribute]
        for layer in self.model_config.layers:
            rope = getattr(layer.attention, "rope", None)
            if rope is not None and not isinstance(rope, ComplexRoPE.Config):
                raise ValueError("HF checkpoint conversion assumes ComplexRoPE.")

        hf_state_dict = dict(hf_state_dict)
        if (
            self.model_config.enable_weight_tying  # pyrefly: ignore [missing-attribute]
            and "lm_head.weight" not in hf_state_dict
        ):
            hf_state_dict["lm_head.weight"] = hf_state_dict["model.embed_tokens.weight"]

        experts = {
            k: hf_state_dict.pop(k)
            for k in list(hf_state_dict)
            if self.experts.is_hf_expert_key(k)
        }
        state_dict = self.experts.from_hf(experts)
        for key, value in hf_state_dict.items():
            match = re.search(r"\.(\d+)\.", key)
            if match is None:
                new_key = self.from_hf_map[key]
            else:
                abstract = re.sub(r"\.\d+\.", ".{}.", key, count=1)
                # pyrefly: ignore [missing-attribute]
                new_key = self.from_hf_map[abstract].format(match.group(1))
            # pyrefly: ignore [unsupported-operation]
            state_dict[new_key] = self._permute_head_tensors(key, value, to_hf=False)
        return self._native_fused_linears_from_hf(state_dict, fuse_routed_experts=True)

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if to_quantized_layout:
            raise ValueError("LFM2 does not export quantized HF checkpoints.")
        state_dict = self._native_fused_linears_to_hf(
            state_dict, split_routed_experts=True
        )
        to_hf_map = {v: k for k, v in self.from_hf_map.items()}

        experts = {
            k: state_dict.pop(k)
            for k in list(state_dict)
            if self.experts.is_native_expert_key(k)
        }
        hf_state_dict = self.experts.to_hf(experts)
        for key, value in state_dict.items():
            match = re.search(r"\.(\d+)\.", key)
            if match is None:
                # A tied lm_head is stored once, as the embedding.
                if (
                    self.model_config.enable_weight_tying  # pyrefly: ignore [missing-attribute]
                    and key == "lm_head.weight"
                ):
                    continue
                new_key = to_hf_map[key]
            else:
                abstract = re.sub(r"\.\d+\.", ".{}.", key, count=1)
                new_key = to_hf_map[abstract].format(match.group(1))
            hf_state_dict[new_key] = self._permute_head_tensors(key, value, to_hf=True)
        return hf_state_dict
