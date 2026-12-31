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

Mistral Medium 3.5 names the text keys ``model.language_model.*`` (head:
``lm_head.weight``). The released FP8 (e4m3) weights, with a scale per tensor,
are dequantized on load, as transformers does with ``dequantize=True``. Exports
are unquantized: drop ``quantization_config`` from the config.json that goes
with one.
"""

from __future__ import annotations

import glob
import json
import logging
import os
from pathlib import Path
from typing import Any, TYPE_CHECKING

import torch
from safetensors import safe_open
from torch.distributed.checkpoint import HuggingFaceStorageReader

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
SCALE_SUFFIXES = (".weight_scale_inv", "_scale_inv", "activation_scale")


def strip_prefix(key: str) -> str:
    if key.startswith("model." + _PREFIX):
        return "model." + key.removeprefix("model." + _PREFIX)
    return key.removeprefix(_PREFIX)


def scale_key(key: str) -> list[str]:
    """Names the FP8 scale of ``key`` can have."""
    names = [key + "_scale_inv"]
    if key.endswith(".weight"):
        names.append(key.removesuffix(".weight") + ".weight_scale_inv")
    return names


class FP8HuggingFaceStorageReader(HuggingFaceStorageReader):
    """Reads an HF checkpoint, dequantizing tensors that have an FP8 scale.

    ``weight * scale`` is computed in fp32 and copied into the target's dtype, as
    transformers' ``Fp8Dequantize``. Tensors without a scale load unchanged.
    """

    def __init__(self, path: str, thread_count: int):
        super().__init__(path=path, thread_count=thread_count)
        self._dir = Path(path)
        self._weight_map: dict[str, str] = {}

    def read_metadata(self) -> Any:
        metadata = super().read_metadata()
        index = self._dir / "model.safetensors.index.json"
        if index.exists():
            with open(index) as f:
                self._weight_map = json.load(f)["weight_map"]
        return metadata

    def _process_read_request(self, f: Any, req: Any, planner: Any) -> None:
        fqn = req.storage_index.fqn
        scale_fqn = next((k for k in scale_key(fqn) if k in self._weight_map), None)
        if scale_fqn is None:
            return super()._process_read_request(f, req, planner)
        slices = tuple(
            slice(offset, offset + length)
            for offset, length in zip(req.storage_offsets, req.lengths)
        )
        tensor = f.get_slice(fqn)[slices].float()
        with safe_open(self._dir / self._weight_map[scale_fqn], framework="pt") as s:
            scale = s.get_tensor(scale_fqn).float()
        if scale.ndim:  # per expert: [E, 1, 1]
            scale = scale[slices[0]]
        target = planner.resolve_tensor(req).detach()
        target.copy_(tensor * scale)
        planner.commit_tensor(req, target)


class Mistral3StateDictAdapter(Llama3StateDictAdapter):
    def __init__(self, model_config: Mistral3Model.Config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        mapping = getattr(self, "fqn_to_index_mapping", None) or {}
        self._new_layout = any(k.startswith("model." + _PREFIX) for k in mapping)
        # pyrefly: ignore [missing-attribute]
        rope = model_config.layers[0].attention.rope
        # ComplexRoPE rotates interleaved pairs, so the adapter reorders Q/K rows.
        # The YaRN RoPE rotates halves, the layout of the HF weights.
        self._reorder_qk = isinstance(rope, ComplexRoPE.Config)

    def _validate_hf_rope_config(self, expected_rope_cls: type) -> None:
        if self._reorder_qk:
            super()._validate_hf_rope_config(expected_rope_cls)

    # pyrefly: ignore [bad-override]
    def _permute(self, w, n_heads_arg):
        return super()._permute(w, n_heads_arg) if self._reorder_qk else w

    # pyrefly: ignore [bad-override]
    def _reverse_permute(self, w, n_heads_arg):
        return super()._reverse_permute(w, n_heads_arg) if self._reorder_qk else w

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        text = {}
        for key, value in hf_state_dict.items():
            if key.startswith(VISION_PREFIXES) or key.endswith(SCALE_SUFFIXES):
                continue
            if value.dtype == torch.float8_e4m3fn:
                # A state dict read straight from the checkpoint files.
                scale = next(
                    hf_state_dict[k] for k in scale_key(key) if k in hf_state_dict
                )
                value = value.float() * scale.float()
            text[strip_prefix(key)] = value
        return super().from_hf(text, is_quantized_layout=is_quantized_layout)

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        """Keys as in the released checkpoints."""
        out = super().to_hf(state_dict, to_quantized_layout=to_quantized_layout)
        if not self._new_layout:
            return {_PREFIX + key: value for key, value in out.items()}
        return {
            (
                "model." + _PREFIX + key.removeprefix("model.")
                if key.startswith("model.")
                else key
            ): value
            for key, value in out.items()
        }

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

    def get_hf_storage_reader(
        self,
        path: str,
        from_quantized: bool = False,
        *,
        thread_count: int | None = None,
    ) -> HuggingFaceStorageReader:
        # Also without from_quantized: copying raw FP8 values would be silently wrong.
        del from_quantized
        return FP8HuggingFaceStorageReader(
            path, thread_count=2 if thread_count is None else thread_count
        )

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


class Mistral3MultimodalStateDictAdapter(Mistral3StateDictAdapter):
    """Adds the vision tower and projector. Ours are named as HF's, except that the
    tower's layers sit at ``vision_encoder.layers``."""

    _NAMES = (
        ("vision_encoder.layers.", "vision_tower.transformer.layers."),
        ("vision_encoder.", "vision_tower."),
        ("vision_projector.", "multi_modal_projector."),
    )

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        text, vision = {}, {}
        # The released layouts differ in the root of the vision keys.
        root = "model." if self._new_layout else ""
        for key, value in state_dict.items():
            for ours, theirs in self._NAMES:
                if key.startswith(ours):
                    vision[root + theirs + key[len(ours) :]] = value
                    break
            else:
                text[key] = value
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
            if not key.startswith(VISION_PREFIXES):
                text[key] = value
                continue
            name = key.removeprefix("model.")
            for ours, theirs in self._NAMES:
                if name.startswith(theirs):
                    vision[ours + name[len(theirs) :]] = value
                    break
        out = super().from_hf(text, is_quantized_layout=is_quantized_layout)
        out.update(vision)
        return out
