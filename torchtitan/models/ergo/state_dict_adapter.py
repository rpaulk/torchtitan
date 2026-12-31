# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Released Ergo checkpoint layout <-> TorchTitan names.

The release holds the layout its training framework exports for serving, which
transformers renames on load. Exports write the same names.

- ``attention.wqkv`` holds all Q rows, then K, then V; ``QKVLinear`` groups them
  per KV head.
- ``gate_kernel``, ``shared_up_proj``, ``shared_down_proj`` and the grouped
  expert weights are stored ``[in, out]``; TorchTitan stores ``[out, in]``.
"""

from __future__ import annotations

import re
from typing import Any, TYPE_CHECKING

import torch

from torchtitan.models.base.state_dict_adapter import StateDictAdapter

if TYPE_CHECKING:
    from .model import ErgoModel

_ROOT = {
    "tok_embeddings.weight": "tok_embeddings.weight",
    "norm.weight": "norm.weight",
    "lm_head.weight": "output.weight",
}
# native -> (released, transpose the last two dims)
_LAYER = {
    "attention.wo.weight": ("attention.wo.weight", False),
    "attention.q_norm.weight": ("attention.q_norm.weight", False),
    "attention.k_norm.weight": ("attention.k_norm.weight", False),
    "attention_norm.weight": ("attention_norm.weight", False),
    "post_attention_norm.weight": ("post_attention_norm.weight", False),
    "ffn_norm.weight": ("ffn_norm.weight", False),
    "post_ffn_norm.weight": ("post_ffn_norm.weight", False),
    "attention_gate.weight": ("post_attention_residual.scale", False),
    "ffn_gate.weight": ("post_ffn_residual.scale", False),
    # The dense MLP.
    "feed_forward.up_proj.weight": ("feed_forward.up.weight", False),
    "feed_forward.down_proj.weight": ("feed_forward.down.weight", False),
    # MoE.
    "feed_forward.router.gate.weight": ("feed_forward.gate_kernel", True),
    "feed_forward.expert_bias_E": ("feed_forward.router_bias", False),
    "feed_forward.routed_experts.w13.weight": ("feed_forward.up_proj", True),
    "feed_forward.routed_experts.w2.weight": ("feed_forward.down_proj", True),
    "feed_forward.routed_experts.w2.norm_weight": (
        "feed_forward.expert_output_norm.scale",
        False,
    ),
    "feed_forward.shared_experts.up_proj.weight": (
        "feed_forward.shared_up_proj",
        True,
    ),
    "feed_forward.shared_experts.down_proj.weight": (
        "feed_forward.shared_down_proj",
        True,
    ),
    "feed_forward.shared_experts.norm.weight": (
        "feed_forward.shared_expert_output_norm.scale",
        False,
    ),
}
_LAYER_REVERSE = {
    released: (native, transpose) for native, (released, transpose) in _LAYER.items()
}
_LAYER_KEY = re.compile(r"^layers\.(\d+)\.(.+)$")
_QKV = "attention.wqkv.weight"


class ErgoStateDictAdapter(StateDictAdapter):
    def __init__(self, model_config: ErgoModel.Config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        attention = model_config.layers[0].attention
        # pyrefly: ignore [missing-attribute]
        self.head_dim = attention.head_dim
        self.n_heads = attention.n_heads
        # pyrefly: ignore [missing-attribute]
        self.n_kv_heads = attention.n_kv_heads

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        del to_quantized_layout
        state_dict = dict(state_dict)
        heads_per_kv = self.n_heads // self.n_kv_heads
        qkv_prefixes = [
            key.removesuffix("wqkv.weight")
            for key in state_dict
            if key.endswith(".qkv_linear.wqkv.weight")
        ]
        out: dict[str, Any] = {}
        for prefix in qkv_prefixes:
            self._split_qkv_linear(
                state_dict,
                prefix=prefix,
                head_dim=self.head_dim,
                heads_per_kv=heads_per_kv,
            )
            # pyrefly: ignore [unsupported-operation]
            layer = _LAYER_KEY.match(prefix)[
                1
            ]  # pyrefly: ignore[unsupported-operation]
            out[f"layers.{layer}.{_QKV}"] = torch.cat(
                [state_dict.pop(f"{prefix}{p}.weight") for p in ("wq", "wk", "wv")]
            )
        for key, value in state_dict.items():
            if key in _ROOT:
                out[_ROOT[key]] = value
                continue
            match = _LAYER_KEY.match(key)
            if match is None or match[2] not in _LAYER:
                raise KeyError(f"Unexpected Ergo key: {key}")
            released, transpose = _LAYER[match[2]]
            out[f"layers.{match[1]}.{released}"] = (
                value.transpose(-2, -1) if transpose else value
            )
        return out

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        del is_quantized_layout
        root = {released: native for native, released in _ROOT.items()}
        out: dict[str, Any] = {}
        qkv_prefixes = []
        for key, value in hf_state_dict.items():
            if key in root:
                out[root[key]] = value
                continue
            match = _LAYER_KEY.match(key)
            if match is None or not (match[2] == _QKV or match[2] in _LAYER_REVERSE):
                raise KeyError(f"Unexpected Ergo key: {key}")
            layer, name = match.groups()
            if name == _QKV:
                prefix = f"layers.{layer}.attention.qkv_linear."
                rows = self.head_dim * self.n_kv_heads
                q_rows = self.head_dim * self.n_heads
                if hasattr(value, "redistribute"):
                    from torch.distributed.tensor import Replicate

                    value = value.redistribute(
                        value.device_mesh, [Replicate()] * value.device_mesh.ndim
                    )
                for projection, part in zip(
                    ("wq", "wk", "wv"), value.split([q_rows, rows, rows])
                ):
                    out[f"{prefix}{projection}.weight"] = part
                qkv_prefixes.append(prefix)
                continue
            native, transpose = _LAYER_REVERSE[name]
            out[f"layers.{layer}.{native}"] = (
                value.transpose(-2, -1) if transpose else value
            )
        for prefix in qkv_prefixes:
            self._merge_qkv_linear(
                out,
                prefix=prefix,
                head_dim=self.head_dim,
                heads_per_kv=self.n_heads // self.n_kv_heads,
            )
        return out
