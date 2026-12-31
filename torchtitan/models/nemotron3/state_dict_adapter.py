# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF <-> torchtitan names for Nemotron 3 (``nemotron_h``) checkpoints.

HF keys are those of the released checkpoints: ``backbone.layers.N.{norm,mixer.*}``, one key per routed expert,
``mtp.layers.*``, ``lm_head``. ``from_hf`` also accepts transformers' ``model.`` prefix and its stacked
``mixer.experts.{up,down}_proj`` [E, out, in].

- attention q/k/v <-> the fused ``qkv_linear.wqkv``;
- the layer's block type (from the model config) says whether ``mixer.*`` is in ``attention`` or ``feed_forward``;
- MTP: ``mtp.layers.0.{enorm,hnorm,eh_proj}`` and ``mtp.layers.<last>.final_layernorm`` are ``mtp.*`` natively.

Nothing is dropped in either direction; unknown keys raise.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from torch.distributed.tensor import DTensor

from torchtitan.models.common.moe.state_dict_adapter import MoEStateDictAdapter

from .config import ATTENTION, MAMBA, MLP, MOE

_ATTENTION_NAMES = {
    "qkv_linear.wq.weight": "q_proj.weight",
    "qkv_linear.wk.weight": "k_proj.weight",
    "qkv_linear.wv.weight": "v_proj.weight",
    "wo.weight": "o_proj.weight",
}
# native block suffix -> HF suffix under mixer., per block type
_MIXER = {
    MAMBA: {
        f"attention.{name}": name
        for name in (
            "in_proj.weight",
            "conv1d.weight",
            "conv1d.bias",
            "dt_bias",
            "A_log",
            "D",
            "norm.weight",
            "out_proj.weight",
        )
    },
    ATTENTION: {f"attention.{k}": v for k, v in _ATTENTION_NAMES.items()},
    MLP: {f"feed_forward.{n}": n for n in ("up_proj.weight", "down_proj.weight")},
    MOE: {
        f"feed_forward.{n}": n
        for n in (
            "gate.weight",
            "gate.e_score_correction_bias",
            "fc1_latent_proj.weight",
            "fc2_latent_proj.weight",
            "shared_experts.up_proj.weight",
            "shared_experts.down_proj.weight",
        )
    },
}
_EXPERTS = {
    "feed_forward.experts.up_proj": "up_proj",
    "feed_forward.experts.down_proj": "down_proj",
}
_HF_EXPERT = re.compile(r"mixer\.experts\.(\d+)\.(up_proj|down_proj)\.weight")
_LAYER = re.compile(r"(layers|mtp\.layers)\.(\d+)\.(.+)")


def _is_single_file(hf_assets_path: str) -> bool:
    index = os.path.join(hf_assets_path, "model.safetensors.index.json")
    if not os.path.exists(index):
        return False
    with open(index) as f:
        return set(json.load(f)["weight_map"].values()) == {"model.safetensors"}


class Nemotron3StateDictAdapter(MoEStateDictAdapter):
    def __init__(self, model_config: Any, hf_assets_path: str | None):
        # The base class reads a shard number from each file name in the index, and a single-file
        # checkpoint (Nano 4B) has none. Without the path it exports one file, as the source does.
        single_file = hf_assets_path is not None and _is_single_file(hf_assets_path)
        super().__init__(model_config, None if single_file else hf_assets_path)
        if single_file:
            self.hf_assets_path = self.export_source_path = hf_assets_path
        self._types = {"layers": [layer.block_type for layer in model_config.layers]}
        self._top = {
            "tok_embeddings.weight": "backbone.embeddings.weight",
            "norm.weight": "backbone.norm_f.weight",
            "lm_head.weight": "lm_head.weight",
        }
        if model_config.mtp is not None:
            self._types["mtp.layers"] = [l.block_type for l in model_config.mtp.layers]
            last = len(model_config.mtp.layers) - 1
            for name in ("enorm", "hnorm", "eh_proj"):
                self._top[f"mtp.{name}.weight"] = f"mtp.layers.0.{name}.weight"
            self._top[
                "mtp.final_layernorm.weight"
            ] = f"mtp.layers.{last}.final_layernorm.weight"
        self._hf_top = {v: k for k, v in self._top.items()}

    def _block_type(self, container: str, layer: int, key: str) -> str:
        types = self._types.get(container, [])
        if layer >= len(types):
            raise KeyError(f"{key}: no such layer in the model config")
        return types[layer]

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        del to_quantized_layout
        out: dict[str, Any] = {}
        for key, value in self._native_fused_linears_to_hf(state_dict).items():
            if key in self._top:
                out[self._top[key]] = value
                continue
            m = _LAYER.fullmatch(key)
            if m is None:
                raise KeyError(f"no HF mapping for {key}")
            container, layer, suffix = m.group(1), int(m.group(2)), m.group(3)
            kind = self._block_type(container, layer, key)
            hf_container = "backbone.layers" if container == "layers" else container
            prefix = f"{hf_container}.{layer}."
            if suffix == "norm.weight":
                out[prefix + suffix] = value
            elif kind == MOE and suffix in _EXPERTS:
                proj = _EXPERTS[suffix]
                template = f"{hf_container}.{{}}.mixer.experts.{{}}.{proj}.weight"
                if isinstance(value, DTensor):
                    abstract = f"{container}.{{}}.{suffix}"
                    self.grouped_expert_weight_placements[abstract] = value.placements
                    self.grouped_expert_weight_shape[abstract] = value.shape
                    self.grouped_expert_weight_mesh[abstract] = value.device_mesh
                    out.update(
                        self._get_local_experts_weights(
                            template, abstract, str(layer), value
                        )
                    )
                else:
                    for expert, weight in enumerate(value.unbind(0)):
                        out[template.format(layer, expert)] = weight
            elif suffix in _MIXER[kind]:
                out[f"{prefix}mixer.{_MIXER[kind][suffix]}"] = value
            else:
                raise KeyError(f"no HF mapping for {key}")
        return out

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        del is_quantized_layout
        out: dict[str, Any] = {}
        # "container.layer" -> {native template: {expert: weight}}
        experts: dict[str, dict[str, dict[int, Any]]] = {}
        for key, value in hf_state_dict.items():
            name = key
            if name.startswith("model."):
                name = "backbone." + name.removeprefix("model.")
            if name in self._hf_top:
                out[self._hf_top[name]] = value
                continue
            m = _LAYER.fullmatch(name.removeprefix("backbone."))
            # Trunk layers carry the prefix and MTP layers do not.
            if m is None or (m.group(1) == "layers") != name.startswith("backbone."):
                raise KeyError(f"unexpected HF key {key}")
            container, layer, suffix = m.group(1), int(m.group(2)), m.group(3)
            kind = self._block_type(container, layer, key)
            prefix = f"{container}.{layer}."
            if suffix == "norm.weight":
                out[prefix + suffix] = value
                continue
            if kind == MOE and (expert := _HF_EXPERT.fullmatch(suffix)):
                abstract = f"{container}.{{}}.feed_forward.experts.{expert.group(2)}"
                layer_key = f"{container}.{layer}"
                experts.setdefault(layer_key, {}).setdefault(abstract, {})[
                    int(expert.group(1))
                ] = value
                if abstract in self.local_experts_indices:
                    stacked = self._concatenate_expert_weights_dtensor(
                        experts, abstract, layer_key
                    )
                else:
                    num_experts = self._num_experts(container, layer)
                    stacked = self._concatenate_expert_weights(
                        experts, abstract, layer_key, num_experts
                    )
                if stacked is not None:
                    out[abstract.format(layer)] = stacked
                continue
            sub = suffix.removeprefix("mixer.")
            if kind == MOE and sub in ("experts.up_proj", "experts.down_proj"):
                out[f"{prefix}feed_forward.{sub}"] = value
                continue
            native = {v: k for k, v in _MIXER[kind].items()}
            if not suffix.startswith("mixer.") or sub not in native:
                raise KeyError(f"unexpected HF key {key} for a {kind} layer")
            out[prefix + native[sub]] = value
        if experts:
            raise ValueError(f"incomplete routed experts in {sorted(experts)}")
        return self._native_fused_linears_from_hf(out)

    def _num_experts(self, container: str, layer: int) -> int:
        config = self.model_config
        # pyrefly: ignore [missing-attribute]
        layers = config.layers if container == "layers" else config.mtp.layers
        return layers[layer].feed_forward.experts.num_experts
