# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF Mistral 3 <-> TorchTitan names for the text model.

Released checkpoints prefix the Llama-style text keys with ``language_model.``
(``model.language_model.`` in an in-memory transformers model, whose head is
``lm_head.weight``). The prefix is stripped before the Llama 3 adapter, which
matches exact names, and added back by ``to_hf``. The vision tower and projector
are not part of the text model: loading skips them and an export copies them
unchanged from the HF checkpoint the run started from.
"""

from __future__ import annotations

import glob
import logging
import os
from typing import Any, TYPE_CHECKING

import torch
from safetensors import safe_open

from torchtitan.models.common.rope import ComplexRoPE
from torchtitan.models.llama3.state_dict_adapter import Llama3StateDictAdapter

if TYPE_CHECKING:
    from .mistral3 import Mistral3Model

logger = logging.getLogger(__name__)

_PREFIX = "language_model."
VISION_PREFIXES = tuple(
    root + name
    for root in ("", "model.")
    for name in ("vision_tower.", "multi_modal_projector.")
)
_PROJECTOR_OUT = "multi_modal_projector.linear_2.weight"


def strip_prefix(key: str) -> str:
    if key.startswith("model." + _PREFIX):
        return "model." + key.removeprefix("model." + _PREFIX)
    return key.removeprefix(_PREFIX)


class Mistral3StateDictAdapter(Llama3StateDictAdapter):
    def __init__(self, model_config: Mistral3Model.Config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        rope = model_config.layers[0].attention.rope
        # ComplexRoPE rotates interleaved pairs, so the adapter reorders Q/K rows.
        # The YaRN RoPE rotates halves, the layout of the HF weights.
        self._reorder_qk = isinstance(rope, ComplexRoPE.Config)

    def _validate_hf_rope_config(self, expected_rope_cls: type) -> None:
        if self._reorder_qk:
            super()._validate_hf_rope_config(expected_rope_cls)

    def _permute(self, w, n_heads_arg):
        return super()._permute(w, n_heads_arg) if self._reorder_qk else w

    def _reverse_permute(self, w, n_heads_arg):
        return super()._reverse_permute(w, n_heads_arg) if self._reorder_qk else w

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        text = {
            strip_prefix(key): value
            for key, value in hf_state_dict.items()
            if not key.startswith(VISION_PREFIXES)
        }
        return super().from_hf(text, is_quantized_layout=is_quantized_layout)

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        """Keys as in the released checkpoints."""
        out = super().to_hf(state_dict, to_quantized_layout=to_quantized_layout)
        return {_PREFIX + key: value for key, value in out.items()}

    def to_hf_export(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        out = self.to_hf(state_dict)
        vision = self.source_vision_weights()
        out.update(vision)
        if self.fqn_to_index_mapping is not None:
            # A save drops tensors the shard index does not list.
            last = max(self.fqn_to_index_mapping.values())
            for key in vision:
                self.fqn_to_index_mapping.setdefault(key, last)
        return out

    def source_vision_weights(self) -> dict[str, torch.Tensor]:
        """The vision weights of ``export_source_path``, as stored there."""
        path = self.export_source_path
        vision: dict[str, torch.Tensor] = {}
        if path is not None and os.path.isdir(path):
            for file in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
                with safe_open(file, framework="pt") as f:
                    for key in f.keys():
                        if key.startswith(VISION_PREFIXES):
                            vision[key] = f.get_tensor(key)
        if not vision:
            logger.warning(
                "The HF export holds text weights only and cannot take images: no "
                "vision weights in the HF checkpoint the run started from "
                f"({path})."
            )
            return vision
        projector = next(
            (v for k, v in vision.items() if k.endswith(_PROJECTOR_OUT)), None
        )
        dim = self.model_config.dim  # pyrefly: ignore [missing-attribute]
        if projector is not None and projector.shape[0] != dim:
            raise ValueError(
                f"{path} holds a different Mistral 3 size: its vision projector "
                f"outputs {projector.shape[0]}, the model has dim {dim}."
            )
        logger.info(f"Copying {len(vision)} vision weights from {path}")
        return vision
