# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF <-> torchtitan keys for Gemma 3.

The layer names are Gemma 4's; the released checkpoints prefix the text keys with
``language_model.model.`` (``model.language_model.`` in an in-memory transformers
model). The text model skips the vision weights on load and copies them unchanged
into an export.
"""

from __future__ import annotations

import glob
import logging
import os
from typing import Any

import torch
from safetensors import safe_open

from torchtitan.models.gemma4.state_dict_adapter import (
    Gemma4StateDictAdapter,
    HF as _GEMMA4_HF,
)

logger = logging.getLogger(__name__)

_HF = "language_model.model."
_VISION_PREFIXES = ("vision_tower.", "multi_modal_projector.")
_PROJECTOR = "multi_modal_projector.mm_input_projection_weight"


class Gemma3StateDictAdapter(Gemma4StateDictAdapter):
    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        out = super().to_hf(state_dict, to_quantized_layout=to_quantized_layout)
        return {_HF + k.removeprefix(_GEMMA4_HF): v for k, v in out.items()}

    def to_hf_export(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        out = self.to_hf(state_dict)
        vision = self._source_towers()
        out.update(vision)
        if self.fqn_to_index_mapping is not None:
            # A save drops tensors the shard index does not list.
            last = max(self.fqn_to_index_mapping.values())
            for key in vision:
                self.fqn_to_index_mapping.setdefault(key, last)
        return out

    def _source_towers(self) -> dict[str, torch.Tensor]:
        """The vision weights of ``export_source_path``, as stored there."""
        path = self.export_source_path
        vision: dict[str, torch.Tensor] = {}
        if path is not None and os.path.isdir(path):
            for file in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
                with safe_open(file, framework="pt") as f:
                    for key in f.keys():
                        if key.startswith(_VISION_PREFIXES):
                            vision[key] = f.get_tensor(key)
        if not vision:
            logger.warning(
                "The HF export holds text weights only and cannot take images: no "
                f"vision weights in the HF checkpoint the run started from ({path})."
            )
            return vision
        projector = vision.get(_PROJECTOR)
        dim = self.model_config.dim  # pyrefly: ignore [missing-attribute]
        if projector is not None and projector.shape[1] != dim:
            raise ValueError(
                f"{path} holds a different Gemma 3 size: its vision projector "
                f"outputs {projector.shape[1]}, the model has dim {dim}."
            )
        return vision

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        text = {}
        for key, value in hf_state_dict.items():
            for prefix in (_HF, _GEMMA4_HF):
                if key.startswith(prefix):
                    text[_GEMMA4_HF + key[len(prefix) :]] = value
        return super().from_hf(text, is_quantized_layout=is_quantized_layout)


class Gemma3MultimodalStateDictAdapter(Gemma3StateDictAdapter):
    """Adds the SigLIP tower and projector; ``position_embedding`` is a bare parameter
    and the released tower keys sit under ``vision_tower.vision_model.``."""

    _TOWER = "vision_tower.vision_model."
    _POSITIONS = "embeddings.position_embedding.weight"
    _PATCH = "embeddings.patch_embedding."

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        text, vision = {}, {}
        for key, value in state_dict.items():
            if key.startswith("vision_projector."):
                name = key.removeprefix("vision_projector.")
                vision["multi_modal_projector." + name] = value
                continue
            if not key.startswith("vision_encoder."):
                text[key] = value
                continue
            name = key.removeprefix("vision_encoder.")
            if name == "position_embedding":
                name = self._POSITIONS
            elif name.startswith("patch_embedding."):
                name = "embeddings." + name
            elif name.startswith("layers."):
                name = "encoder." + name
            vision[self._TOWER + name] = value
        out = super().to_hf(text, to_quantized_layout=to_quantized_layout)
        out.update(vision)
        return out

    def to_hf_export(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        return self.to_hf(state_dict)  # the model holds its vision weights

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        text, vision = {}, {}
        for key, value in hf_state_dict.items():
            # An in-memory transformers model prefixes "model." and may drop
            # "vision_model.".
            name = key.removeprefix("model.")
            if name.startswith("multi_modal_projector."):
                name = name.removeprefix("multi_modal_projector.")
                vision["vision_projector." + name] = value
            elif name.startswith("vision_tower."):
                name = name.removeprefix("vision_tower.").removeprefix("vision_model.")
                if name == self._POSITIONS:
                    name = "position_embedding"
                name = name.removeprefix("embeddings.").removeprefix("encoder.")
                vision["vision_encoder." + name] = value
            else:
                text[key] = value
        out = super().from_hf(text, is_quantized_layout=is_quantized_layout)
        out.update(vision)
        return out
