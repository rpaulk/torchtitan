# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF Mistral 4 <-> TorchTitan names for the text model.

Text keys are ``model.*`` / ``lm_head.weight`` in a ``Mistral4ForCausalLM`` and carry
``language_model.`` in the released multimodal (Mistral 3) checkpoints. Vision
weights are skipped on load and copied unchanged by an export.

The releases store FP8 (e4m3) weights with a per-tensor scale
(``weight_scale_inv``; ``<name>_scale_inv`` ``[E, 1, 1]`` for experts). They are
dequantized on load, as transformers does with ``dequantize=True``. The activation
scales of HF's FP8 inference path are unused. Exports are unquantized: drop
``quantization_config`` from the config.json that goes with one.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, TYPE_CHECKING

import torch
from safetensors import safe_open
from torch.distributed.checkpoint import HuggingFaceStorageReader
from torch.distributed.tensor import DTensor, Shard

from torchtitan.models.base.state_dict_adapter import StateDictAdapter
from torchtitan.models.mistral3.state_dict_adapter import (
    _strip_prefix,
    _VISION_PREFIXES,
    Mistral3StateDictAdapter,
)

if TYPE_CHECKING:
    from .model import Mistral4Model

_PREFIX = "language_model."

_ROOT = {
    "model.embed_tokens.weight": "tok_embeddings.weight",
    "model.norm.weight": "norm.weight",
    "lm_head.weight": "lm_head.weight",
}
_LAYER = {
    "input_layernorm.weight": "attention_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    **{
        f"self_attn.{hf}.{p}": f"attention.{tt}.{p}"
        for hf, tt in (
            ("q_proj", "wq"),
            ("q_a_proj", "wq_a"),
            ("q_a_layernorm", "q_norm"),
            ("q_b_proj", "wq_b"),
            ("kv_a_proj_with_mqa", "wkv_a"),
            ("kv_a_layernorm", "kv_norm"),
            ("kv_b_proj", "wkv_b"),
            ("o_proj", "wo"),
        )
        for p in ("weight", "bias")
    },
    "mlp.gate.weight": "feed_forward.gate.weight",
    "mlp.experts.gate_up_proj": "feed_forward.experts_w13.weight",
    "mlp.experts.down_proj": "feed_forward.experts_w2.weight",
    "mlp.shared_experts.gate_proj.weight": "feed_forward.shared_experts.w1.weight",
    "mlp.shared_experts.up_proj.weight": "feed_forward.shared_experts.w3.weight",
    "mlp.shared_experts.down_proj.weight": "feed_forward.shared_experts.w2.weight",
    # Dense layers below first_k_dense_replace.
    "mlp.gate_proj.weight": "feed_forward.w1.weight",
    "mlp.up_proj.weight": "feed_forward.w3.weight",
    "mlp.down_proj.weight": "feed_forward.w2.weight",
}
_LAYER_REVERSE = {tt: hf for hf, tt in _LAYER.items()}
_HF_LAYER = re.compile(r"^(?:model\.)?layers\.(\d+)\.(.+)$")
_TT_LAYER = re.compile(r"^layers\.(\d+)\.(.+)$")
_SCALE_SUFFIXES = (".weight_scale_inv", "_scale_inv", "activation_scale")


def _scale_key(key: str) -> list[str]:
    """Names the FP8 scale of ``key`` can have."""
    names = [key + "_scale_inv"]
    if key.endswith(".weight"):
        names.append(key.removesuffix(".weight") + ".weight_scale_inv")
    return names


class _FP8HuggingFaceStorageReader(HuggingFaceStorageReader):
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
        scale_fqn = next((k for k in _scale_key(fqn) if k in self._weight_map), None)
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


class Mistral4StateDictAdapter(StateDictAdapter):
    def __init__(self, model_config: Mistral4Model.Config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        # The released checkpoints are multimodal and prefix the text keys.
        mapping = getattr(self, "fqn_to_index_mapping", None) or {}
        self._hf_prefix = (
            _PREFIX if any(k.startswith(_PREFIX) for k in mapping) else ""
        )

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        out = {}
        for key, value in hf_state_dict.items():
            if key.startswith(_VISION_PREFIXES) or key.endswith(_SCALE_SUFFIXES):
                continue
            if value.dtype == torch.float8_e4m3fn:
                # A state dict read straight from the checkpoint files.
                scale = next(
                    hf_state_dict[k] for k in _scale_key(key) if k in hf_state_dict
                )
                value = value.float() * scale.float()
            name = _strip_prefix(key)
            if name in _ROOT:
                out[_ROOT[name]] = value
                continue
            if name == "model.language_model.norm.weight":
                name = "model.norm.weight"
            match = _HF_LAYER.match(name)
            if match is None or match[2] not in _LAYER:
                raise KeyError(f"Unexpected HF Mistral 4 key: {key}")
            index, suffix = match.groups()
            native_key = f"layers.{index}.{_LAYER[suffix]}"
            if suffix == "mlp.experts.gate_up_proj":
                # [E, 2F, D] -> [E, 2, F, D]
                value = value.unflatten(1, (2, value.shape[1] // 2))
                if (
                    isinstance(value, DTensor)
                    and native_key in self._qkv_linear_sharding
                ):
                    value = value.redistribute(*self._qkv_linear_sharding[native_key])
            out[native_key] = value
        if (
            # pyrefly: ignore [missing-attribute]
            self.model_config.enable_weight_tying
            and "lm_head.weight" not in out
        ):
            out["lm_head.weight"] = out["tok_embeddings.weight"]
        return self._native_fused_linears_from_hf(out)

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        """Keys as in the checkpoint at ``hf_assets_path``."""
        del to_quantized_layout  # Same names; only the FP8 scales are extra.
        root = {tt: hf for hf, tt in _ROOT.items()}
        out = {}
        for key, value in self._native_fused_linears_to_hf(state_dict).items():
            if (
                key == "lm_head.weight"
                # pyrefly: ignore [missing-attribute]
                and self.model_config.enable_weight_tying
            ):
                continue
            if key in root:
                name = root[key]
            else:
                match = _TT_LAYER.match(key)
                if match is None or match[2] not in _LAYER_REVERSE:
                    raise KeyError(f"Unexpected Mistral 4 key: {key}")
                index, suffix = match.groups()
                name = f"model.layers.{index}.{_LAYER_REVERSE[suffix]}"
                if suffix == "feed_forward.experts_w13.weight":
                    if isinstance(value, DTensor):
                        # FSDP shards F. Flattening (2, F) then gives a strided
                        # shard, which the HF reader and writer treat as
                        # contiguous, silently scrambling the weights. Shard the
                        # experts instead.
                        self._qkv_linear_sharding[key] = (
                            value.device_mesh,
                            value.placements,
                        )
                        value = value.redistribute(
                            value.device_mesh,
                            [Shard(0) if p.is_shard() else p for p in value.placements],
                        )
                    value = value.flatten(1, 2)
            out[self._hf_prefix + name] = value
        return out

    def to_hf_export(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        out = self.to_hf(state_dict)
        if not self._hf_prefix:
            return out
        vision = Mistral3StateDictAdapter._source_vision_weights(self)
        out.update(vision)
        if self.fqn_to_index_mapping is not None:
            # A save drops tensors the shard index does not list.
            last = max(self.fqn_to_index_mapping.values())
            for key in (*out,):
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
        return _FP8HuggingFaceStorageReader(
            path, thread_count=2 if thread_count is None else thread_count
        )
