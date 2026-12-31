# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF <-> torchtitan keys for DiffusionGemma.

The release stores the shared text weights under ``model.decoder.`` (the encoder's are tied to them),
the text keys being Gemma 4's. Only the encoder's ``layer_scalar`` buffers are stored a second time,
with the same values: loading checks and drops them, exporting writes them again.
"""

from __future__ import annotations

import re
from typing import Any

import torch

from torchtitan.models.gemma4.state_dict_adapter import Gemma4StateDictAdapter, HF

DECODER = "model.decoder."
_ENCODER_SCALAR = "model.encoder.language_model.layers.{}.layer_scalar"
_ENCODER_SCALAR_RE = re.compile(
    r"model\.encoder\.language_model\.layers\.(\d+)\.layer_scalar"
)
# torchtitan prefix -> HF prefix
_PREFIXES = {
    "vision_encoder.": "model.encoder.vision_tower.",
    "vision_projector.": "model.encoder.embed_vision.",
}
# torchtitan key <-> HF suffix after "model.decoder.self_conditioning."
_SC = "model.decoder.self_conditioning."
_SC_MAP = {
    "self_conditioning.pre_norm.weight": _SC + "pre_norm.weight",
    "self_conditioning.mlp.w2.weight": _SC + "down_proj.weight",
}
_SC_W13 = "self_conditioning.mlp.w13.weight"
_SC_GATE_UP = (_SC + "gate_proj.weight", _SC + "up_proj.weight")


class DiffusionGemmaStateDictAdapter(Gemma4StateDictAdapter):
    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        text, out = {}, {}
        for key, value in state_dict.items():
            if key in _SC_MAP:
                out[_SC_MAP[key]] = value
            elif key == _SC_W13:
                out[_SC_GATE_UP[0]], out[_SC_GATE_UP[1]] = value[0], value[1]
            elif key.startswith(tuple(_PREFIXES)):
                prefix = next(p for p in _PREFIXES if key.startswith(p))
                out[_PREFIXES[prefix] + key[len(prefix) :]] = value
            else:
                text[key] = value
        for key, value in (
            super().to_hf(text, to_quantized_layout=to_quantized_layout).items()
        ):
            assert key.startswith(HF)
            rest = key[len(HF) :]
            out[DECODER + rest] = value
            if rest.endswith("layer_scalar"):
                out[_ENCODER_SCALAR.format(rest.split(".")[1])] = value
        return out

    def to_hf_export(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        return self.to_hf(state_dict)  # the model holds its vision encoder

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        text, out = {}, {}
        hf_of_sc = {v: k for k, v in _SC_MAP.items()}
        gate_up = {}
        for key, value in hf_state_dict.items():
            if key in hf_of_sc:
                out[hf_of_sc[key]] = value
            elif key in _SC_GATE_UP:
                gate_up[key] = value
            elif key.startswith(DECODER):
                text[HF + key[len(DECODER) :]] = value
            elif m := _ENCODER_SCALAR_RE.fullmatch(key):
                twin = hf_state_dict.get(f"{DECODER}layers.{m.group(1)}.layer_scalar")
                if (
                    type(value) is torch.Tensor
                    and twin is not None
                    and value.device.type != "meta"
                    and not torch.equal(value, twin)
                ):
                    raise ValueError(f"{key} differs from the decoder's")
            else:
                for ours, theirs in _PREFIXES.items():
                    if key.startswith(theirs):
                        out[ours + key[len(theirs) :]] = value
                        break
                else:
                    raise KeyError(f"unexpected HF key {key}")
        if gate_up:
            out[_SC_W13] = torch.stack([gate_up[k] for k in _SC_GATE_UP])
        out.update(super().from_hf(text, is_quantized_layout=is_quantized_layout))
        return out
