# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF OlmoHybridForCausalLM <-> TorchTitan names.

HF keeps the Gated DeltaNet projections and the attention Q/K/V separate. The
released checkpoints also store three convolutions, ``q_conv1d``, ``k_conv1d``
and ``v_conv1d``, which HF's model merges into one ``conv1d`` when it loads them.
Folders written by HF's ``save_pretrained`` use other
names and do not load. Rotary embeddings, when configured, are HF's
rotate-half ones, so Q and K rows are not permuted.
"""

from __future__ import annotations

import re
from typing import Any, TYPE_CHECKING

from torchtitan.models.base.state_dict_adapter import StateDictAdapter

if TYPE_CHECKING:
    from .model import OlmoHybridModel

_ROOT = {
    "model.embed_tokens.weight": "tok_embeddings.weight",
    "model.norm.weight": "norm.weight",
    "lm_head.weight": "lm_head.weight",
}
_MLP = {
    "mlp.gate_proj.weight": "feed_forward.w1.weight",
    "mlp.up_proj.weight": "feed_forward.w3.weight",
    "mlp.down_proj.weight": "feed_forward.w2.weight",
}
_ATTENTION_LAYER = _MLP | {
    "self_attn.q_proj.weight": "attention.qkv_linear.wq.weight",
    "self_attn.k_proj.weight": "attention.qkv_linear.wk.weight",
    "self_attn.v_proj.weight": "attention.qkv_linear.wv.weight",
    "self_attn.o_proj.weight": "attention.wo.weight",
    "self_attn.q_norm.weight": "attention.q_norm_all.weight",
    "self_attn.k_norm.weight": "attention.k_norm_all.weight",
    "post_attention_layernorm.weight": "attention_norm.weight",
    "post_feedforward_layernorm.weight": "ffn_norm.weight",
}
_LINEAR_LAYER = _MLP | {
    "input_layernorm.weight": "attention_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "linear_attn.q_proj.weight": "attention.in_proj_q.weight",
    "linear_attn.k_proj.weight": "attention.in_proj_k.weight",
    "linear_attn.v_proj.weight": "attention.in_proj_v.weight",
    "linear_attn.g_proj.weight": "attention.in_proj_z.weight",
    "linear_attn.a_proj.weight": "attention.in_proj_a.weight",
    "linear_attn.b_proj.weight": "attention.in_proj_b.weight",
    "linear_attn.A_log": "attention.A_log",
    "linear_attn.dt_bias": "attention.dt_bias",
    "linear_attn.o_norm.weight": "attention.norm.weight",
    "linear_attn.o_proj.weight": "attention.out_proj.weight",
    "linear_attn.q_conv1d.weight": "attention.conv_q.weight",
    "linear_attn.k_conv1d.weight": "attention.conv_k.weight",
    "linear_attn.v_conv1d.weight": "attention.conv_v.weight",
}
_HF_CONV = "linear_attn.conv1d.weight"
_TT_CONVS = tuple(f"attention.conv_{name}.weight" for name in "qkv")
_HF_LAYER = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_TT_LAYER = re.compile(r"^layers\.(\d+)\.(.+)$")


class OlmoHybridStateDictAdapter(StateDictAdapter):
    def __init__(
        self, model_config: OlmoHybridModel.Config, hf_assets_path: str | None
    ):
        super().__init__(model_config, hf_assets_path)

    def _is_linear(self, layer: int) -> bool:
        from torchtitan.models.common.attention.gdn import GDN

        # pyrefly: ignore [missing-attribute]
        return isinstance(self.model_config.layers[layer].attention, GDN.Config)

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if to_quantized_layout:
            raise ValueError("OLMo Hybrid does not support quantized HF checkpoints.")
        root = {tt: hf for hf, tt in _ROOT.items()}
        maps = [
            {tt: hf for hf, tt in layer.items()}
            for layer in (_ATTENTION_LAYER, _LINEAR_LAYER)
        ]
        out: dict[str, Any] = {}
        for key, value in self._native_fused_linears_to_hf(state_dict).items():
            # pyrefly: ignore [missing-attribute]
            if key == "lm_head.weight" and self.model_config.enable_weight_tying:
                continue
            if match := _TT_LAYER.match(key):
                name = maps[self._is_linear(int(match[1]))][match[2]]
                out[f"model.layers.{match[1]}.{name}"] = value
            else:
                out[root[key]] = value
        return out

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if is_quantized_layout:
            raise ValueError("OLMo Hybrid does not support quantized HF checkpoints.")
        out: dict[str, Any] = {}
        for key, value in hf_state_dict.items():
            if key.startswith("mtp"):
                # HF ignores these too.
                continue
            match = _HF_LAYER.match(key)
            if match is None:
                out[_ROOT[key]] = value
                continue
            layer, name = int(match[1]), match[2]
            if name == _HF_CONV:
                # The HF model's merged layout: rows are q, then k, then v.
                # pyrefly: ignore [missing-attribute]
                gdn = self.model_config.layers[layer].attention
                key_dim = gdn.n_key_heads * gdn.key_head_dim
                value_dim = gdn.n_heads * gdn.value_head_dim
                parts = value.split([key_dim, key_dim, value_dim])
                for conv, part in zip(_TT_CONVS, parts, strict=True):
                    out[f"layers.{layer}.{conv}"] = part
                continue
            names = _LINEAR_LAYER if self._is_linear(layer) else _ATTENTION_LAYER
            out[f"layers.{layer}.{names[name]}"] = value
        # pyrefly: ignore [missing-attribute]
        if self.model_config.enable_weight_tying:
            out.setdefault("lm_head.weight", out["tok_embeddings.weight"])
        return self._native_fused_linears_from_hf(out)
