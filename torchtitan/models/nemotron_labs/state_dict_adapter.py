# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF Nemotron-Labs names <-> TorchTitan names, reusing Llama 3's Q/K permutation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torchtitan.models.llama3.state_dict_adapter import Llama3StateDictAdapter

if TYPE_CHECKING:
    from .model import NemotronLabsDiffusionModel


class NemotronLabsDiffusionStateDictAdapter(Llama3StateDictAdapter):
    def __init__(
        self,
        model_config: NemotronLabsDiffusionModel.Config,
        hf_assets_path: str | None,
    ):
        # pyrefly: ignore [bad-argument-type]
        super().__init__(model_config, hf_assets_path)
        # The checkpoint nests the backbone under ``encoder`` and names the
        # vocabulary head ``diffusion_head``; it serves both streams. Layer keys
        # stay in Llama 3's spelling here and are renamed on the way in and out,
        # so its Q/K row permutation applies.
        renamed = {
            "model.embed_tokens.weight": "encoder.embed_tokens.weight",
            "model.norm.weight": "encoder.norm.weight",
            "lm_head.weight": "diffusion_head.weight",
        }
        # pyrefly: ignore [bad-assignment]
        self.from_hf_map = {
            renamed.get(key, key): value
            for key, value in self.from_hf_map.items()
            if not key.endswith("inv_freq")
        }

    def from_hf(self, hf_state_dict, *, is_quantized_layout: bool = False):
        return super().from_hf(
            _rename_layers(hf_state_dict, "encoder.layers.", "model.layers."),
            is_quantized_layout=is_quantized_layout,
        )

    def to_hf(self, state_dict, *, to_quantized_layout: bool = False):
        return _rename_layers(
            super().to_hf(state_dict, to_quantized_layout=to_quantized_layout),
            "model.layers.",
            "encoder.layers.",
        )


def _rename_layers(state_dict, old: str, new: str):
    return {
        (new + key[len(old) :] if key.startswith(old) else key): value
        for key, value in state_dict.items()
    }


_DIFFUSION_NAMES = {
    "replaid_embedding_matrix.matrix": "diffusion.embedding",
    "replaid_input_linear.weight": "diffusion.input_proj",
    "replaid_selfcond_linear.weight": "diffusion.selfcond_proj",
    "replaid_gamma_linear.weight": "diffusion.gamma_proj",
    "noise_schedule.increment_values": "diffusion.increments",
    "gamma_bounds.endpoint_values": "diffusion.endpoints",
}


class NemotronLabsSigmaStateDictAdapter(NemotronLabsDiffusionStateDictAdapter):
    def __init__(self, model_config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        self.from_hf_map.update(_DIFFUSION_NAMES)
