# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF Phi-4 (``phi3``) <-> TorchTitan names.

HF stores ``qkv_proj`` as rows [q, k, v] and ``gate_up_proj`` as rows [gate, up].
Both are split into Llama's separate tensors and handed to the Llama 3 adapter.
"""

# Shape suffixes: Q = q/k/v projection rows (heads x head width), D = model dim,
# H = heads, W = head width, R = rotated width.

from __future__ import annotations

from typing import Any

import torch

from torchtitan.models.base.state_dict_adapter import dtensor_safe
from torchtitan.models.llama3.state_dict_adapter import Llama3StateDictAdapter

_QKV = ".self_attn.qkv_proj.weight"
_GATE_UP = ".mlp.gate_up_proj.weight"


@dtensor_safe
def _split(value: torch.Tensor, sizes: list[int]) -> tuple[torch.Tensor, ...]:
    return tuple(part.clone() for part in value.split(sizes, dim=0))


class Phi4StateDictAdapter(Llama3StateDictAdapter):
    def _first_attention(self) -> Any:
        """The attention config of layer 0; every layer has the same shape."""
        config: Any = self.model_config
        return config.layers[0].attention

    # With a partial RoPE only the first ``rope.dim`` rows of a head are rotated,
    # so only those move between HF's half-split and the adjacent-pair layout.
    @dtensor_safe
    def _permute(self, w, n_heads_arg):
        return self._on_rotary_rows(super()._permute, w, n_heads_arg)

    @dtensor_safe
    def _reverse_permute(self, w, n_heads_arg):
        return self._on_rotary_rows(super()._reverse_permute, w, n_heads_arg)

    def _on_rotary_rows(self, permute, w_QD, n_heads):
        rope = self._first_attention().rope
        num_rows, dim = w_QD.shape
        head_dim = num_rows // n_heads
        if rope.dim == head_dim:
            return permute(w_QD, n_heads)
        w_HWD = w_QD.view(n_heads, head_dim, dim)
        rotary_HRD = permute(w_HWD[:, : rope.dim].reshape(-1, dim), n_heads).view(
            n_heads, rope.dim, dim
        )
        return torch.cat((rotary_HRD, w_HWD[:, rope.dim :]), dim=1).reshape(
            num_rows, dim
        )

    def _qkv_sizes(self) -> list[int]:
        attn = self._first_attention()
        head_dim = attn.qkv_linear.head_dim
        kv = (attn.n_kv_heads or attn.n_heads) * head_dim
        return [attn.n_heads * head_dim, kv, kv]

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        sizes = self._qkv_sizes()
        split_state: dict[str, Any] = {}
        for key, value in hf_state_dict.items():
            if key.endswith(_QKV):
                prefix = key.removesuffix("qkv_proj.weight")
                for name, part in zip("qkv", _split(value, sizes)):
                    split_state[f"{prefix}{name}_proj.weight"] = part
            elif key.endswith(_GATE_UP):
                prefix = key.removesuffix("gate_up_proj.weight")
                half = [value.shape[0] // 2] * 2
                gate, up = _split(value, half)
                split_state[f"{prefix}gate_proj.weight"] = gate
                split_state[f"{prefix}up_proj.weight"] = up
            else:
                split_state[key] = value
        return super().from_hf(split_state, is_quantized_layout=is_quantized_layout)

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        out = super().to_hf(state_dict, to_quantized_layout=to_quantized_layout)
        for key in [k for k in out if k.endswith(".self_attn.q_proj.weight")]:
            prefix = key.removesuffix("q_proj.weight")
            out[f"{prefix}qkv_proj.weight"] = torch.cat(
                [out.pop(f"{prefix}{name}_proj.weight") for name in "qkv"], dim=0
            )
        for key in [k for k in out if k.endswith(".mlp.gate_proj.weight")]:
            prefix = key.removesuffix("gate_proj.weight")
            out[f"{prefix}gate_up_proj.weight"] = torch.cat(
                [out.pop(key), out.pop(f"{prefix}up_proj.weight")], dim=0
            )
        return out
