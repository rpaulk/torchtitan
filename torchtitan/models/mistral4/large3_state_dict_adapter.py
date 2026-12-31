# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mistral's consolidated checkpoint layout <-> TorchTitan names, text model.

The releases use Mistral's own names, with one tensor per routed expert. Instruct
stores most matrices in FP8 (e4m3) with one bfloat16 scale per 128x128 block
(``<name>.weight_scale``); they are dequantized on load. Vision weights are not
loaded and not exported, so an export is text only, unquantized: drop
``quantization_config`` from the params.json that goes with it.

For loading, ``to_hf`` keeps the experts grouped, under ``layers.N.experts.w13`` and
``layers.N.experts.w2``, and the storage reader assembles them from the per-expert
tensors, for any sharding of the grouped weight. An export writes the released
per-expert names.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, TYPE_CHECKING

import torch
from safetensors import safe_open
from torch.distributed.checkpoint import HuggingFaceStorageReader
from torch.distributed.checkpoint.hf_storage import _HFStorageInfo
from torch.distributed.checkpoint.metadata import (
    ChunkStorageMetadata,
    MetadataIndex,
    TensorProperties,
    TensorStorageMetadata,
)
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from torchtitan.models.base.state_dict_adapter import StateDictAdapter

if TYPE_CHECKING:
    from .large3 import MistralLarge3Model

# The release's shard index, and the one a torchtitan export writes.
_INDEXES = ("consolidated.safetensors.index.json", "model.safetensors.index.json")
_VISION = (
    "vision_encoder.",
    "vision_language_adapter.",
    "patch_merger.",
    "pre_mm_projector_norm.",
)
_ROOT = {
    "tok_embeddings.weight": "tok_embeddings.weight",
    "norm.weight": "norm.weight",
    "output.weight": "lm_head.weight",
}
_LAYER = {
    "attention_norm.weight": "attention_norm.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    **{
        f"attention.{released}.weight": f"attention.{native}.weight"
        for released, native in (
            ("wq_a", "wq_a"),
            ("q_a_norm", "q_norm"),
            ("wq_b", "wq_b"),
            ("wkv_a_with_mqa", "wkv_a"),
            ("kv_a_norm", "kv_norm"),
            ("wkv_b", "wkv_b"),
            ("wo", "wo"),
        )
    },
    "gate.weight": "feed_forward.gate.weight",
    **{
        f"shared_experts.w{i}.weight": f"feed_forward.shared_experts.w{i}.weight"
        for i in (1, 2, 3)
    },
    # Dense layers below first_k_dense_replace.
    **{f"feed_forward.w{i}.weight": f"feed_forward.w{i}.weight" for i in (1, 2, 3)},
    # The grouped experts, assembled by the storage reader.
    "experts.w13.weight": "feed_forward.experts_w13.weight",
    "experts.w2.weight": "feed_forward.experts_w2.weight",
}
_LAYER_REVERSE = {native: released for released, native in _LAYER.items()}
_LAYER_KEY = re.compile(r"^layers\.(\d+)\.(.+)$")
_EXPERT_KEY = re.compile(r"^layers\.(\d+)\.experts\.(\d+)\.w([123])\.weight$")
_GROUPED_KEY = re.compile(r"^layers\.(\d+)\.experts\.(w13|w2)\.weight$")
_SCALE_SUFFIX = ".weight_scale"


def _dequantize(
    weight: torch.Tensor,
    scale: torch.Tensor,
    offsets: tuple[int, ...] = (0, 0),
    block: int = 128,
) -> torch.Tensor:
    """``weight * scale`` in fp32 for a matrix slice that starts at ``offsets``."""
    rows, cols = (
        torch.arange(o, o + n) // block for o, n in zip(offsets, weight.shape)
    )
    return weight.float() * scale.float()[rows][:, cols].to(weight.device)


def _weight_map(path: str | Path) -> dict[str, str] | None:
    for name in _INDEXES:
        if (index := Path(path) / name).exists():
            with open(index) as f:
                return json.load(f)["weight_map"]
    return None


class _MistralStorageReader(HuggingFaceStorageReader):
    """Reads a consolidated checkpoint, dequantizing FP8 and grouping experts."""

    def __init__(self, path: str, thread_count: int):
        super().__init__(path=path, thread_count=thread_count)
        self._dir = Path(path)
        self._weight_map: dict[str, str] = {}

    def read_metadata(self) -> Any:
        metadata = super().read_metadata()
        weight_map = _weight_map(self._dir)
        if weight_map is None:
            raise FileNotFoundError(f"No shard index ({_INDEXES}) in {self._dir}.")
        self._weight_map = weight_map
        experts: dict[str, set[int]] = {}
        for key in self._weight_map:
            if match := _EXPERT_KEY.match(key):
                experts.setdefault(match[1], set()).add(int(match[2]))
        for layer, ids in experts.items():
            num = len(ids)
            prefix = f"layers.{layer}.experts."
            up = metadata.state_dict_metadata[prefix + "0.w1.weight"].size
            down = metadata.state_dict_metadata[prefix + "0.w2.weight"].size
            for name, shape, first in (
                ("w13", torch.Size([num, 2, *up]), "0.w1.weight"),
                ("w2", torch.Size([num, *down]), "0.w2.weight"),
            ):
                key = prefix + name + ".weight"
                offsets = torch.Size([0] * len(shape))
                metadata.state_dict_metadata[key] = TensorStorageMetadata(
                    properties=TensorProperties(dtype=torch.bfloat16),
                    size=shape,
                    chunks=[ChunkStorageMetadata(offsets=offsets, sizes=shape)],
                )
                metadata.storage_data[MetadataIndex(key, offsets)] = _HFStorageInfo(
                    relative_path=str(
                        self._dir / self._weight_map[prefix + first]
                    ),
                    shape=shape,
                    dtype=torch.bfloat16,
                )
        return metadata

    def _read_matrix(
        self, key: str, offsets: tuple[int, ...], lengths: tuple[int, ...]
    ) -> torch.Tensor:
        """A slice of a released tensor, dequantized if it has a scale."""
        slices = tuple(slice(o, o + n) for o, n in zip(offsets, lengths))
        with safe_open(self._dir / self._weight_map[key], framework="pt") as f:
            tensor = f.get_slice(key)[slices]
        scale_key = key.removesuffix(".weight") + _SCALE_SUFFIX
        if scale_key not in self._weight_map:
            return tensor
        with safe_open(self._dir / self._weight_map[scale_key], framework="pt") as f:
            scale = f.get_tensor(scale_key)
        return _dequantize(tensor, scale, offsets)

    def _process_read_request(self, f: Any, req: Any, planner: Any) -> None:
        del f
        fqn = req.storage_index.fqn
        offsets, lengths = tuple(req.storage_offsets), tuple(req.lengths)
        target = planner.resolve_tensor(req).detach()
        match = _GROUPED_KEY.match(fqn)
        if match is None:
            target.copy_(self._read_matrix(fqn, offsets, lengths))
        else:
            layer, name = match.groups()
            # [E, F, D] or [E, 2, F, D], with part 0 = w1 and part 1 = w3.
            if name == "w2":
                parts = [(None, 2)]
            else:
                parts = [
                    (i, (1, 3)[offsets[1] + i]) for i in range(lengths[1])
                ]
            for e in range(lengths[0]):
                for part, w in parts:
                    key = f"layers.{layer}.experts.{offsets[0] + e}.w{w}.weight"
                    out = target[e] if part is None else target[e, part]
                    out.copy_(self._read_matrix(key, offsets[-2:], lengths[-2:]))
        planner.commit_tensor(req, target)


class MistralLarge3StateDictAdapter(StateDictAdapter):
    def __init__(
        self, model_config: MistralLarge3Model.Config, hf_assets_path: str | None
    ):
        super().__init__(model_config, hf_assets_path)
        if hf_assets_path and (weight_map := _weight_map(hf_assets_path)):
            self.fqn_to_index_mapping = {
                key: int(re.findall(r"\d+", file)[0])
                for key, file in weight_map.items()
            }

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        """Also takes a dict read straight from the checkpoint files."""
        out: dict[str, Any] = {}
        experts: dict[tuple[str, str], dict[tuple[int, int], torch.Tensor]] = {}
        for key, value in hf_state_dict.items():
            if key.startswith(_VISION) or key.endswith(_SCALE_SUFFIX):
                continue
            if value.dtype == torch.float8_e4m3fn:
                scale = hf_state_dict[key.removesuffix(".weight") + _SCALE_SUFFIX]
                value = _dequantize(value, scale)
            if key in _ROOT:
                out[_ROOT[key]] = value
            elif match := _EXPERT_KEY.match(key):
                layer, expert, w = match.groups()
                name = "w2" if w == "2" else "w13"
                experts.setdefault((layer, name), {})[
                    (int(expert), int(w == "3"))
                ] = value
            else:
                match = _LAYER_KEY.match(key)
                if match is None or match[2] not in _LAYER:
                    raise KeyError(f"Unexpected Mistral Large 3 key: {key}")
                out[f"layers.{match[1]}.{_LAYER[match[2]]}"] = value
        for (layer, name), tensors in experts.items():
            stacked = torch.stack([tensors[k] for k in sorted(tensors)])
            if name == "w13":
                stacked = stacked.unflatten(0, (-1, 2))
            out[f"layers.{layer}.feed_forward.experts_{name}.weight"] = stacked
        return self._native_fused_linears_from_hf(out)

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        """Released names, with the experts grouped: the destination of a load."""
        del to_quantized_layout  # Same names; only the FP8 scales are extra.
        root = {native: released for released, native in _ROOT.items()}
        out = {}
        for key, value in self._native_fused_linears_to_hf(state_dict).items():
            if key in root:
                out[root[key]] = value
                continue
            match = _LAYER_KEY.match(key)
            if match is None or match[2] not in _LAYER_REVERSE:
                raise KeyError(f"Unexpected Mistral Large 3 key: {key}")
            out[f"layers.{match[1]}.{_LAYER_REVERSE[match[2]]}"] = value
        return out

    def to_hf_export(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        """The released layout: one tensor per expert.

        A sharded expert weight is resharded by expert, and each rank writes its
        own experts from host memory.
        """
        out = {}
        for key, value in self.to_hf(state_dict).items():
            match = _GROUPED_KEY.match(key)
            if match is None:
                out[key] = value
                continue
            layer, name = match.groups()
            first = 0
            if isinstance(value, DTensor):
                placements = [
                    Shard(0) if p.is_shard() else p for p in value.placements
                ]
                value = value.redistribute(value.device_mesh, placements)
                _, offset = compute_local_shape_and_global_offset(
                    value.shape, value.device_mesh, value.placements
                )
                first, value = offset[0], value.to_local()
            value = value.detach().cpu()
            for e in range(value.shape[0]):
                prefix = f"layers.{layer}.experts.{first + e}."
                if name == "w2":
                    out[prefix + "w2.weight"] = value[e].clone()
                else:
                    out[prefix + "w1.weight"] = value[e, 0].clone()
                    out[prefix + "w3.weight"] = value[e, 1].clone()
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
        return _MistralStorageReader(
            path, thread_count=4 if thread_count is None else thread_count
        )
