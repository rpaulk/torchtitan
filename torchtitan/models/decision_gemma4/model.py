# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma 4 decision models.

- ``letter`` readout: the stock Gemma 4 model; the answer letter is read from
  ``lm_head``.
- ``slots`` readout: ``lm_head`` is replaced by a 24-output head (GEV-style,
  ``autotrust/GEV-26B-Decide``), untied from the embedding.
"""

from dataclasses import dataclass, fields
from functools import partial
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.components.checkpointer import ParamCheckpointType
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import LoRATransform
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.gemma4 import build_model_config
from torchtitan.models.gemma4.model import (
    Gemma4LMHead,
    Gemma4Model,
    Gemma4SDPAInnerAttention,
    GLOBAL,
)
from torchtitan.models.gemma4.sharding import unsharded_state_sharding_config
from torchtitan.models.gemma4.state_dict_adapter import Gemma4StateDictAdapter

from .format import NUM_SLOTS

# Keys of the head in an HF export, and in GEV's head.safetensors without the prefix.
HEAD_PREFIX = "decision_head."
_HEAD_MAP = {"lm_head.weight": "proj.weight", "lm_head.bias": "proj.bias"}
LORA_TARGETS = [
    "qkv.wq",
    "qkv.wk",
    "qkv.wv",
    "attention.wo",
    # The dense FFN only; the routed experts are not adapted.
    "feed_forward.w13",
    "feed_forward.w2",
]


class DecisionHead(Gemma4LMHead):
    """Linear ``[dim -> 24]`` with bias, computed in fp32, with Gemma's soft cap."""

    @dataclass(kw_only=True, slots=True)
    class Config(Gemma4LMHead.Config):
        pass

    def _linear(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        return F.linear(
            input.float(), weight.float(), None if bias is None else bias.float()
        )


class SlotStateDictAdapter(Gemma4StateDictAdapter):
    """Gemma 4 mapping for a model whose ``lm_head`` is the decision head.

    HF base checkpoints hold no head; an export adds it under ``decision_head.``.
    """

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        head = {
            HEAD_PREFIX + _HEAD_MAP[k]: v
            for k, v in state_dict.items()
            if k in _HEAD_MAP
        }
        out = super().to_hf(
            {k: v for k, v in state_dict.items() if k not in _HEAD_MAP},
            to_quantized_layout=to_quantized_layout,
        )
        out.update(head)
        return out

    def to_hf_export(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        out = super().to_hf_export(state_dict)
        if self.fqn_to_index_mapping is not None:
            # A save drops tensors the shard index does not list.
            last = max(self.fqn_to_index_mapping.values())
            for key in out:
                if key.startswith(HEAD_PREFIX):
                    self.fqn_to_index_mapping.setdefault(key, last)
        return out

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        head = {
            k: hf_state_dict[HEAD_PREFIX + v]
            for k, v in _HEAD_MAP.items()
            if HEAD_PREFIX + v in hf_state_dict
        }
        out = super().from_hf(
            {
                k: v
                for k, v in hf_state_dict.items()
                if not k.startswith(HEAD_PREFIX)
            },
            is_quantized_layout=is_quantized_layout,
        )
        # The base mapping ties lm_head to the embedding.
        out.pop("lm_head.weight", None)
        out.update(head)
        return out


class Gemma4SlotModel(Gemma4Model):
    state_dict_adapter_cls = SlotStateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Gemma4Model.Config):
        pass


def use_flex_on_global_layers(config: Gemma4Model.Config) -> None:
    """Switch the global layers from SDPA to FlexAttention, in place.

    ``models/gemma4`` keeps global layers on SDPA (see ``_inner_attention`` there);
    check_parity.py compares the two backends' logits and gradients on real weights.
    """
    for layer in config.layers:
        attention = layer.attention
        if attention.layer_type == GLOBAL and isinstance(
            attention.inner_attention, Gemma4SDPAInnerAttention.Config
        ):
            attention.inner_attention = FlexInnerAttention.Config(
                sharding_config=attention.inner_attention.sharding_config
            )


def decision_model_config(
    flavor: str,
    *,
    readout: str,
    parallelism: ParallelismConfig,
    seq_len: int,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> Gemma4Model.Config:
    """``attn_backend="flex"`` puts FlexAttention on every layer, sliding and global."""
    config = build_model_config(
        flavor,
        parallelism=parallelism,
        seq_len=seq_len,
        attn_backend=attn_backend,
        hf_assets_path=hf_assets_path,
    )
    if attn_backend == "flex":
        use_flex_on_global_layers(config)
    if readout == "letter":
        return config
    if readout != "slots":
        raise ValueError(f"readout must be 'letter' or 'slots', got {readout!r}")
    if parallelism.tensor_parallel_degree > 1:
        raise ValueError("The slots head does not support tensor parallelism")
    lm_head = config.lm_head
    values = {
        f.name: getattr(config, f.name) for f in fields(config) if f.init
    }
    values["enable_weight_tying"] = False
    values["lm_head"] = DecisionHead.Config(
        in_features=config.dim,
        out_features=NUM_SLOTS,
        bias=True,
        param_init={
            "weight": partial(nn.init.trunc_normal_, std=0.02),
            "bias": nn.init.zeros_,
        },
        softcapping=lm_head.softcapping or 30.0,
        preserve_dtype_params=("weight", "bias"),
        sharding_config=unsharded_state_sharding_config(
            "weight", "bias", enable_sp=parallelism.enable_sequence_parallel
        ),
    )
    return Gemma4SlotModel.Config(**values)


def lora_transform(rank: int = 32, alpha: float = 64.0, *, readout: str) -> LoRATransform:
    """Rank and alpha of the released GEV adapter. No LoRA dropout (unsupported)."""
    return LoRATransform(
        rank=rank,
        alpha=alpha,
        target_modules=LORA_TARGETS,
        trainable_modules=["lm_head"] if readout == "slots" else [],
    )


def new_head_type(key: str) -> ParamCheckpointType:
    """Full fine-tune with the slots head: the base checkpoint holds no head."""
    if key.startswith("lm_head."):
        return ParamCheckpointType.NEW
    return ParamCheckpointType.CHECKPOINT


def lora_param_checkpoint_type(transform: LoRATransform):
    def param_checkpoint_type(key: str) -> ParamCheckpointType:
        if key.startswith("lm_head.") and "lm_head" in transform.trainable_modules:
            return ParamCheckpointType.NEW
        return transform.param_checkpoint_type(key)

    return param_checkpoint_type


__all__ = [
    "DecisionHead",
    "Gemma4SlotModel",
    "HEAD_PREFIX",
    "LORA_TARGETS",
    "SlotStateDictAdapter",
    "decision_model_config",
    "lora_param_checkpoint_type",
    "lora_transform",
    "new_head_type",
    "use_flex_on_global_layers",
]
