# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF <-> torchtitan keys for the Gemma 4 vision/audio weights; text keys go to the text adapter.

Encoder submodules are named as in the release, so only the top-level prefixes differ.
"""

from __future__ import annotations

from typing import Any

from .state_dict_adapter import Gemma4StateDictAdapter, HF

# torchtitan prefix -> HF prefix
_PREFIXES = {
    "vision_encoder.": "model.vision_tower.",
    "audio_encoder.": "model.audio_tower.",
    "vision_projector.": "model.embed_vision.",
    "audio_projector.": "model.embed_audio.",
}
_UNIFIED_VISION = "model.vision_embedder."  # 12B's encoder-free embedder


class Gemma4MultimodalStateDictAdapter(Gemma4StateDictAdapter):
    def __init__(self, model_config: Any, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        self.prefixes = dict(_PREFIXES)
        if model_config.unified:
            self.prefixes["vision_encoder."] = _UNIFIED_VISION

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        text, out = {}, {}
        for key, value in state_dict.items():
            for ours, theirs in self.prefixes.items():
                if key.startswith(ours):
                    out[theirs + key[len(ours) :]] = value
                    break
            else:
                text[key] = value
        out.update(super().to_hf(text, to_quantized_layout=to_quantized_layout))
        return out

    def to_hf_export(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        return self.to_hf(state_dict)  # the model holds its encoders

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        text, out = {}, {}
        for key, value in hf_state_dict.items():
            if key.startswith(HF):
                text[key] = value
                continue
            for ours, theirs in self.prefixes.items():
                if key.startswith(theirs):
                    out[ours + key[len(theirs) :]] = value
                    break
            else:
                raise KeyError(f"unexpected HF key {key}")
        out.update(super().from_hf(text, is_quantized_layout=is_quantized_layout))
        return out
