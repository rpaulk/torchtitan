# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF Nemotron <-> TorchTitan names.

Llama's, plus the norm biases and an MLP with ``up_proj``/``down_proj`` only. The
partial RoPE permutes just the rotated rows of q and k, as Phi-4's does. Norm
weights are stored as HF stores them (``gamma - 1``).
"""

from __future__ import annotations

from torchtitan.models.phi4.state_dict_adapter import Phi4StateDictAdapter


class NemotronStateDictAdapter(Phi4StateDictAdapter):
    def __init__(self, model_config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        for hf_name, name in (
            ("input_layernorm", "attention_norm"),
            ("post_attention_layernorm", "ffn_norm"),
        ):
            self.from_hf_map[f"model.layers.{{}}.{hf_name}.bias"] = (
                f"layers.{{}}.{name}.bias"
            )
        self.from_hf_map["model.norm.bias"] = "norm.bias"
        for name in ("up_proj", "down_proj"):
            self.from_hf_map[f"model.layers.{{}}.mlp.{name}.weight"] = (
                f"layers.{{}}.feed_forward.{name}.weight"
            )
        del self.from_hf_map["model.layers.{}.mlp.gate_proj.weight"]

    def to_hf(self, state_dict, *, to_quantized_layout: bool = False):
        # Phi-4's adapter would refuse the MLP; only its RoPE row permute is wanted.
        return super(Phi4StateDictAdapter, self).to_hf(
            state_dict, to_quantized_layout=to_quantized_layout
        )
