# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The ``MoE`` of ports whose HF experts compute in the activations' dtype.

Used by the LFM2 MoE and Jamba ports. ``MoE`` and its router are the stock ones; the
experts (also the Cohere2 MoE port's) skip the stock bfloat16 cast. HF stores
each expert's projections separately, or stacked in an in-memory ``state_dict()``;
``ExpertStateDictAdapter`` converts both to and from the grouped weights.

Expert parallelism is not wired up.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor

from torchtitan.models.common.activation import UnaryActivationFn
from torchtitan.models.common.config_utils import (
    make_moe_config,
    make_routed_experts_config,
    make_router_config,
)
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.moe.state_dict_adapter import MoEStateDictAdapter

# TODO: move Gemma4GroupedLinear and Gemma4RoutedExperts to models/common, so
# that this module stops importing a model folder.
from torchtitan.models.gemma4.moe import Gemma4GroupedLinear, Gemma4RoutedExperts

__all__ = [
    "ExpertStateDictAdapter",
    "HFDtypeRoutedExperts",
    "make_hf_dtype_moe_config",
]


class HFDtypeRoutedExperts(Gemma4RoutedExperts):
    """Routed experts computing in the input's dtype, pluggable into ``MoE``.

    Gemma 4's class keeps HF's precision (no bfloat16 cast); ``MoE`` also passes
    ``padding_mask_T``, which the stock dispatch does not use either.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Gemma4RoutedExperts.Config):
        pass

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        routing_map_TE: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del padding_mask_T
        return super().forward(x_TD, topk_scores_TK, topk_expert_ids_TK, routing_map_TE)


def make_hf_dtype_moe_config(
    *,
    dim: int,
    hidden_dim: int,
    num_experts: int,
    top_k: int,
    score_func: UnaryActivationFn.Config,
    route_norm: bool,
    initializer_range: float,
    enable_sp: bool,
    route_norm_epsilon: float = 1e-20,
    route_scale: float = 1.0,
    expert_bias: bool = False,
) -> MoE.Config:
    """``expert_bias`` keeps a fixed routing bias loaded from the checkpoint: it is
    added to the scores for the top-k choice only, and never updated."""
    normal = partial(nn.init.normal_, std=initializer_range)
    experts = make_routed_experts_config(
        dim=dim,
        hidden_dim=hidden_dim,
        num_experts=num_experts,
        top_k=top_k,
        param_init={name: normal for name in ("w1_EFD", "w2_EDF", "w3_EFD")},
        enable_ep=False,
    )

    def as_config(cls, base):
        return cls.Config(
            **{
                f.name: getattr(base, f.name)
                for f in dataclasses.fields(base)
                if f.init
            }
        )

    experts = dataclasses.replace(
        experts,
        w13=as_config(Gemma4GroupedLinear, experts.w13),
        w2=as_config(Gemma4GroupedLinear, experts.w2),
    )
    moe = make_moe_config(
        num_experts=num_experts,
        router=make_router_config(
            dim=dim,
            num_experts=num_experts,
            gate_param_init={"weight": normal},
            score_func=score_func,
            top_k=top_k,
            route_norm=route_norm,
            route_norm_epsilon=route_norm_epsilon,
            route_scale=route_scale,
        ),
        routed_experts=as_config(HFDtypeRoutedExperts, experts),
        # A non-None coefficient is what makes MoE hold and apply the bias.
        load_balance_coeff=1e-3 if expert_bias else None,
        enable_sp=enable_sp,
    )
    return dataclasses.replace(moe, freeze_expert_bias=expert_bias)


class ExpertStateDictAdapter(MoEStateDictAdapter):
    """Converts only the expert weights; the model's adapter handles the rest.

    ``names`` maps HF's gate, up and down projection names, in that order.
    ``from_hf`` returns the logical ``routed_experts.{w1_EFD,w3_EFD,w2.weight}``
    keys and ``to_hf`` takes them.
    """

    def __init__(self, model_config: Any, names: tuple[str, str, str]):
        super().__init__(model_config, None)
        self.gate, self.up, self.down = names
        self._tt_to_hf = {
            "w1_EFD": self.gate,
            "w3_EFD": self.up,
            "w2.weight": self.down,
        }
        self._hf_to_tt = {v: k for k, v in self._tt_to_hf.items()}
        self._per_expert = re.compile(
            r"^model\.layers\.(\d+)\.feed_forward\.experts\.(\d+)\."
            rf"({self.gate}|{self.up}|{self.down})\.weight$"
        )
        self._stacked = re.compile(
            r"^model\.layers\.(\d+)\.feed_forward\.experts\.(gate_up_proj|down_proj)$"
        )
        self._native = re.compile(
            r"^layers\.(\d+)\.feed_forward\.routed_experts\.(w1_EFD|w3_EFD|w2\.weight)$"
        )

    def _num_experts(self, layer: str) -> int:
        # pyrefly: ignore [missing-attribute]
        return self.model_config.layers[int(layer)].feed_forward.num_experts

    def is_hf_expert_key(self, key: str) -> bool:
        return bool(self._per_expert.match(key) or self._stacked.match(key))

    def is_native_expert_key(self, key: str) -> bool:
        return bool(self._native.match(key))

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        del is_quantized_layout
        out = {}
        per_layer: dict[str, dict[str, dict[int, torch.Tensor]]] = {}
        for key, value in hf_state_dict.items():
            if match := self._stacked.match(key):
                prefix = f"layers.{match[1]}.feed_forward.routed_experts."
                if match[2] == "down_proj":
                    out[prefix + "w2.weight"] = value
                else:  # [E, 2F, D]
                    out[prefix + "w1_EFD"], out[prefix + "w3_EFD"] = value.chunk(2, 1)
                continue
            match = self._per_expert.match(key)
            assert match, key
            layer, expert, name = match.groups()
            abstract = f"layers.{{}}.feed_forward.routed_experts.{self._hf_to_tt[name]}"
            experts = per_layer.setdefault(layer, {}).setdefault(abstract, {})
            experts[int(expert)] = value
        for layer, weights in list(per_layer.items()):
            for abstract in list(weights):
                if abstract in self.local_experts_indices:
                    # to_hf saw sharded DTensors: rebuild with their placements.
                    stacked = self._concatenate_expert_weights_dtensor(
                        per_layer, abstract, layer
                    )
                else:
                    stacked = self._concatenate_expert_weights(
                        per_layer, abstract, layer, self._num_experts(layer)
                    )
                assert stacked is not None, f"experts missing in layer {layer}"
                out[abstract.format(layer)] = stacked
        return out

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        del to_quantized_layout
        out = {}
        for key, value in state_dict.items():
            match = self._native.match(key)
            assert match, key
            layer, name = match.groups()
            abstract = f"layers.{{}}.feed_forward.routed_experts.{name}"
            hf = (
                f"model.layers.{{}}.feed_forward.experts.{{}}."
                f"{self._tt_to_hf[name]}.weight"
            )
            if isinstance(value, DTensor):
                self.grouped_expert_weight_placements[abstract] = value.placements
                self.grouped_expert_weight_shape[abstract] = value.shape
                self.grouped_expert_weight_mesh[abstract] = value.device_mesh
                out.update(self._get_local_experts_weights(hf, abstract, layer, value))
            else:
                for expert, weight in enumerate(value.unbind(0)):
                    out[hf.format(layer, expert)] = weight
        return out
