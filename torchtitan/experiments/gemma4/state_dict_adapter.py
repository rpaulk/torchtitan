# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF <-> torchtitan key mapping for Gemma 4 text weights.

HF keys are the released checkpoints' ``model.language_model.*``. The text model holds no vision/audio
weights (``mm_state_dict_adapter`` maps those for the multimodal model): loading skips them, and an
export copies them unchanged from the HF checkpoint the run started from, so that it stays usable for
image and audio input. Differences handled here:
- dense MLP gate_proj/up_proj <-> fused ``feed_forward.w13.weight`` [2, F, D];
- KV-shared layers: released E2B/E4B checkpoints still store k_proj/v_proj/k_norm for them, but HF's model
  never uses them; from_hf drops them, to_hf does not emit them;
- ``lm_head`` is tied to the embedding (no separate HF key);
- MoE: router.{proj,scale,per_expert_scale} and experts.down_proj map 1:1; experts.gate_up_proj [E, 2F, D]
  is viewed as routed_experts.w13.weight [E, 2, F, D].
"""

from __future__ import annotations

import glob
import json
import logging
import os
import re
from typing import Any, TYPE_CHECKING

import torch
from safetensors import safe_open
from torch.distributed.tensor import DTensor, Shard

from torchtitan.models.base.state_dict_adapter import StateDictAdapter

if TYPE_CHECKING:
    # model.py imports this module to set Gemma4Model.state_dict_adapter_cls.
    from .model import Gemma4Model

logger = logging.getLogger(__name__)

HF = "model.language_model."
# Released vision/audio weights, outside the text model.
TOWER_PREFIXES = (
    "model.vision_tower.",
    "model.audio_tower.",
    "model.embed_vision.",
    "model.embed_audio.",
    "model.vision_embedder.",  # 12B
)
_PROJECTOR = "model.embed_vision.embedding_projection.weight"

# torchtitan suffix (after "layers.N.") <-> HF suffix (after "layers.N.")
_LAYER_MAP = {
    "attention.qkv_linear.wq.weight": "self_attn.q_proj.weight",
    "attention.qkv_linear.wk.weight": "self_attn.k_proj.weight",
    "attention.qkv_linear.wv.weight": "self_attn.v_proj.weight",
    "attention.wo.weight": "self_attn.o_proj.weight",
    "attention.q_norm.weight": "self_attn.q_norm.weight",
    "attention.k_norm.weight": "self_attn.k_norm.weight",
    "attention_norm.weight": "input_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "ffn_norm.weight": "pre_feedforward_layernorm.weight",
    "post_ffn_norm.weight": "post_feedforward_layernorm.weight",
    "post_ffn_norm_1.weight": "post_feedforward_layernorm_1.weight",
    "pre_ffn_norm_2.weight": "pre_feedforward_layernorm_2.weight",
    "post_ffn_norm_2.weight": "post_feedforward_layernorm_2.weight",
    "feed_forward.w2.weight": "mlp.down_proj.weight",
    "ple.per_layer_input_gate.weight": "per_layer_input_gate.weight",
    "ple.per_layer_projection.weight": "per_layer_projection.weight",
    "ple.post_per_layer_input_norm.weight": "post_per_layer_input_norm.weight",
    "layer_scalar": "layer_scalar",
    "moe.gate.weight": "router.proj.weight",
    "moe.scale": "router.scale",
    "moe.per_expert_scale": "router.per_expert_scale",
    "moe.routed_experts.w2.weight": "experts.down_proj",
}
_TOP_MAP = {
    "tok_embeddings.weight": "embed_tokens.weight",
    "norm.weight": "norm.weight",
    "ple.tok_embeddings_per_layer.weight": "embed_tokens_per_layer.weight",
    "ple.per_layer_model_projection.weight": "per_layer_model_projection.weight",
    "ple.per_layer_projection_norm.weight": "per_layer_projection_norm.weight",
}
_HF_LAYER = {v: k for k, v in _LAYER_MAP.items()}
_HF_TOP = {v: k for k, v in _TOP_MAP.items()}
_W13 = "feed_forward.w13.weight"
_EXPERT_W13 = "moe.routed_experts.w13.weight"  # [E, 2, F, D]
_HF_EXPERT_GATE_UP = "experts.gate_up_proj"  # [E, 2F, D]
_LAYER_RE = re.compile(r"layers\.(\d+)\.(.+)")


class Gemma4StateDictAdapter(StateDictAdapter):
    def __init__(self, model_config: Gemma4Model.Config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        self.kv_shared = {
            i
            for i, layer in enumerate(model_config.layers)
            if layer.attention.is_kv_shared_layer
        }

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        del to_quantized_layout  # Gemma 4 has no separate quantized key names.
        out: dict[str, Any] = {}
        for key, value in state_dict.items():
            if key == "lm_head.weight":
                continue  # tied to embed_tokens
            if key in _TOP_MAP:
                out[HF + _TOP_MAP[key]] = value
                continue
            m = _LAYER_RE.fullmatch(key)
            if m is None:
                raise KeyError(f"no HF mapping for {key}")
            i, rest = m.group(1), m.group(2)
            prefix = f"{HF}layers.{i}."
            if rest == _W13:
                out[prefix + "mlp.gate_proj.weight"] = value[0]
                out[prefix + "mlp.up_proj.weight"] = value[1]
            elif rest == _EXPERT_W13:
                if isinstance(value, DTensor):
                    # FSDP may shard F. Flattening (2, F) then gives a strided
                    # shard, which the HF reader and writer treat as contiguous,
                    # silently scrambling the weights. Shard the experts instead.
                    self._qkv_linear_sharding[key] = (
                        value.device_mesh,
                        value.placements,
                    )
                    value = value.redistribute(
                        value.device_mesh,
                        [Shard(0) if p.is_shard() else p for p in value.placements],
                    )
                out[prefix + _HF_EXPERT_GATE_UP] = value.flatten(1, 2)
            elif rest in _LAYER_MAP:
                out[prefix + _LAYER_MAP[rest]] = value
            else:
                raise KeyError(f"no HF mapping for {key}")
        return out

    def to_hf_export(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        out = self.to_hf(state_dict)
        towers = self._source_towers()
        out.update(towers)
        if self.fqn_to_index_mapping is not None:
            # A save drops tensors the shard index does not list.
            last = max(self.fqn_to_index_mapping.values())
            for key in towers:
                self.fqn_to_index_mapping.setdefault(key, last)
        return out

    def _source_towers(self) -> dict[str, torch.Tensor]:
        """The vision/audio weights of ``export_source_path``, as stored there."""
        path = self.export_source_path
        towers: dict[str, torch.Tensor] = {}
        if path is not None and os.path.isdir(path):
            for file in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
                with safe_open(file, framework="pt") as f:
                    for key in f.keys():
                        if key.startswith(TOWER_PREFIXES):
                            towers[key] = f.get_tensor(key)
        if not towers:
            logger.warning(
                "The HF export holds text weights only and cannot take images or "
                "audio: no vision/audio weights in the HF checkpoint the run "
                f"started from ({path})."
            )
            return towers
        projector = towers.get(_PROJECTOR)
        dim = self.model_config.dim  # pyrefly: ignore [missing-attribute]
        if projector is not None and projector.shape[0] != dim:
            raise ValueError(
                f"{path} holds a different Gemma 4 size: its vision projector "
                f"outputs {projector.shape[0]}, the model has dim {dim}."
            )
        logger.info(f"Copying {len(towers)} vision/audio weights from {path}")
        return towers

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        del is_quantized_layout
        out: dict[str, Any] = {}
        gate_up: dict[str, dict[str, torch.Tensor]] = {}
        for key, value in hf_state_dict.items():
            if not key.startswith(HF):
                continue  # vision/audio towers, multimodal embedders
            rest = key[len(HF) :]
            if rest in _HF_TOP:
                out[_HF_TOP[rest]] = value
                continue
            m = _LAYER_RE.fullmatch(rest)
            if m is None:
                raise KeyError(f"unexpected HF key {key}")
            i, suffix = int(m.group(1)), m.group(2)
            if i in self.kv_shared and suffix in (
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.k_norm.weight",
            ):
                continue  # stored in the release but unused by the model
            if suffix in ("mlp.gate_proj.weight", "mlp.up_proj.weight"):
                gate_up.setdefault(str(i), {})[suffix.split(".")[1]] = value
            elif suffix == _HF_EXPERT_GATE_UP:
                native_key = f"layers.{i}.{_EXPERT_W13}"
                w13 = value.unflatten(1, (2, -1))
                if isinstance(w13, DTensor) and native_key in self._qkv_linear_sharding:
                    w13 = w13.redistribute(*self._qkv_linear_sharding[native_key])
                out[native_key] = w13
            elif suffix in _HF_LAYER:
                out[f"layers.{i}.{_HF_LAYER[suffix]}"] = value
            else:
                raise KeyError(f"unexpected HF key {key}")
        for i, parts in gate_up.items():
            out[f"layers.{i}.{_W13}"] = torch.stack(
                [parts["gate_proj"], parts["up_proj"]]
            )
        if "tok_embeddings.weight" in out:
            out["lm_head.weight"] = out["tok_embeddings.weight"]
        return out
