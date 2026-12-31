# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Build a ``WindowedVisionEncoder`` config from a HF ``vision_config``."""

from functools import partial
from typing import Any

import spmd_types as spmd
import torch.nn as nn
from spmd_types import SpmdType

from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common.attention import DeterministicVarlenInnerAttention
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import GELU
from torchtitan.models.common.norm import InputDtypeRMSNorm
from torchtitan.models.common.rope import CosSinVisionRoPE
from torchtitan.models.common.vision_encoder import VisionAttention
from torchtitan.models.common.vision_encoder_sharding import (
    invariant_norm_sharding_config,
    vision_attention_sharding_config,
    vision_colwise_sharding_config,
    vision_inner_attention_sharding_config,
    vision_invariant_linear_sharding_config,
    vision_rope_sharding_config,
    vision_rowwise_sharding_config,
)
from torchtitan.models.qwen3_5.sharding import vision_merger_sharding_config
from torchtitan.models.qwen3_5.vision_encoder import PatchMerger
from .vision_encoder import WindowedVisionBlock, WindowedVisionEncoder


def make_vision_encoder_config(
    vision: dict[str, Any], *, projector_dim: int | None = None
) -> WindowedVisionEncoder.Config:
    """``projector_dim`` is the text dim of a model with a projector after the merger."""
    dim = vision["hidden_size"]
    heads = vision["num_heads"]
    kv_heads = vision.get("num_key_value_heads") or heads
    head_dim = dim // heads
    hidden = vision["intermediate_size"]
    merge = vision["spatial_merge_size"]
    merged = dim * merge**2
    out_dim = vision["out_hidden_size"]
    if vision.get("hidden_act", "silu") != "silu":
        raise NotImplementedError("The vision MLP supports only silu.")
    init = {
        "weight": partial(nn.init.normal_, std=vision.get("initializer_range", 0.02)),
        "bias": nn.init.zeros_,
    }

    def linear(i: int, o: int, sharding, bias: bool = True) -> Linear.Config:
        return Linear.Config(
            in_features=i,
            out_features=o,
            bias=bias,
            param_init=init if bias else {"weight": init["weight"]},
            sharding_config=sharding,
        )

    def column(i: int, o: int) -> Linear.Config:
        return linear(i, o, vision_colwise_sharding_config())

    def row(i: int, o: int) -> Linear.Config:
        return linear(i, o, vision_rowwise_sharding_config())

    def qkv(o: int) -> Linear.Config:
        return linear(dim, o, vision_colwise_sharding_config(input_tp=spmd.R))

    norm = InputDtypeRMSNorm.Config(
        normalized_shape=dim,
        eps=1e-6,
        param_init={"weight": nn.init.ones_},
        sharding_config=invariant_norm_sharding_config(),
    )
    rope = vision.get("rope_parameters") or {}
    block = WindowedVisionBlock.Config(
        norm1=norm,
        norm2=norm,
        attn=VisionAttention.Config(
            dim=dim,
            num_heads=heads,
            rope=CosSinVisionRoPE.Config(
                dim=head_dim,
                max_context_length=4096,
                theta=rope.get("rope_theta", 10000.0),
                sharding_config=vision_rope_sharding_config(),
            ),
            wq=qkv(dim),
            wk=qkv(kv_heads * head_dim),
            wv=qkv(kv_heads * head_dim),
            proj=row(dim, dim),
            inner_attention=DeterministicVarlenInnerAttention.Config(
                sharding_config=vision_inner_attention_sharding_config()
            ),
            sharding_config=vision_attention_sharding_config(positions_dp=spmd.V),
        ),
        gate_proj=column(dim, hidden),
        up_proj=column(dim, hidden),
        down_proj=row(hidden, dim),
    )
    return WindowedVisionEncoder.Config(
        num_layers=vision["depth"],
        fullatt_block_indexes=tuple(vision["fullatt_block_indexes"]),
        window_size=vision["window_size"],
        patch_size=vision["patch_size"],
        temporal_patch_size=vision["temporal_patch_size"],
        in_channels=vision["in_channels"],
        spatial_merge_size=merge,
        patch_embed_proj=linear(
            vision["in_channels"]
            * vision["temporal_patch_size"]
            * vision["patch_size"] ** 2,
            dim,
            vision_invariant_linear_sharding_config(),
            bias=False,
        ),
        block=block,
        merger=PatchMerger.Config(
            spatial_merge_size=merge,
            merged_hidden_size=merged,
            # pyrefly: ignore [bad-argument-type]
            norm=InputDtypeRMSNorm.Config(
                normalized_shape=dim,
                eps=1e-6,
                param_init={"weight": nn.init.ones_},
                sharding_config=invariant_norm_sharding_config(),
            ),
            # HF's merger uses the exact GELU.
            act_fn=GELU.Config(approximate="none"),
            fc1=column(merged, merged),
            fc2=row(merged, out_dim),
            sharding_config=vision_merger_sharding_config(),
        ),
        projector=(
            None
            if projector_dim is None
            else linear(
                out_dim, projector_dim, vision_invariant_linear_sharding_config()
            )
        ),
        # As for Qwen3.5: invariant inside, DP-local features out.
        sharding_config=ShardingConfig(
            output_shardings=SpmdType({"dp": spmd.V, "cp": spmd.I, "tp": spmd.I})
        ),
    )
