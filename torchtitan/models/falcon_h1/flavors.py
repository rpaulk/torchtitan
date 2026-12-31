# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Falcon-H1 flavors. Every setting is read from the checkpoint's config.json."""

import json
import math
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import spmd_types as spmd
import torch
import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common import Conv1d, Linear
from torchtitan.models.common.config_utils import (
    get_attention_config,
    make_ffn_config,
    make_gqa_config,
)
from torchtitan.models.common.decoder_sharding import (
    dense_param_placement,
    lm_head_sharding_config,
    norm_sharding_config,
    residual_activation_placement,
    token_embedding_sharding_config,
    token_id_placement,
)
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.norm import SiLUGatedGroupRMSNorm
from torchtitan.models.common.rope import CosSinRoPE

from .mamba import FalconH1Mamba
from .model import (
    FalconH1Attention,
    FalconH1Embedding,
    FalconH1FeedForward,
    FalconH1LMHead,
    FalconH1Model,
    FalconH1TransformerBlock,
)

__all__ = ["MODEL_FLAVORS", "build_model_config", "make_model_config"]

# Base and instruct checkpoints share a size's shapes. "100M" is the multilingual
# Tiny model; "7B" also covers Falcon-H1R 7B.
MODEL_FLAVORS = ("90M", "100M", "0.5B", "1.5B", "3B", "7B", "34B")

_NORM_INIT: dict[str, Callable] = {"weight": nn.init.ones_}


def _init_a_log(a_log: torch.Tensor) -> None:
    """log(1 .. num_heads), as HF."""
    with torch.no_grad():
        # new_ones keeps the tensor type of ``a_log``, which may be a DTensor.
        a_log.copy_(a_log.new_ones(a_log.shape).cumsum(-1).log())


def _init_embedding(weight: torch.Tensor, *, std: float, pad_token_id: int) -> None:
    nn.init.normal_(weight, std=std)
    with torch.no_grad():
        weight[pad_token_id].zero_()


def _replicated(*names: str) -> ShardingConfig:
    return ShardingConfig(
        state_shardings={name: dense_param_placement(tp=spmd.I) for name in names}
    )


def _mamba_config(hf: dict[str, Any], *, std: float) -> FalconH1Mamba.Config:
    dim = hf["hidden_size"]
    inner = hf.get("mamba_d_ssm")
    if inner is None:
        inner = hf.get("mamba_expand", 2) * dim
    heads, groups = hf["mamba_n_heads"], hf.get("mamba_n_groups", 1)
    state, kernel = hf["mamba_d_state"], hf["mamba_d_conv"]
    head_dim = hf.get("mamba_d_head", "auto")
    head_dim = inner // heads if head_dim == "auto" else head_dim
    if head_dim * heads != inner or heads % groups or inner % groups:
        raise ValueError("Inconsistent Mamba head, group and state sizes.")
    conv_dim = inner + 2 * groups * state
    normal: dict[str, Any] = {"weight": partial(nn.init.normal_, std=std)}

    def linear(i: int, o: int) -> Linear.Config:
        return Linear.Config(
            in_features=i,
            out_features=o,
            param_init=normal,
            sharding_config=_replicated("weight"),
        )

    conv_bias = hf.get("mamba_conv_bias", True)
    conv_init: dict[str, Any] = dict(normal)
    if conv_bias:
        conv_init["bias"] = nn.init.zeros_
    norm = None
    if hf.get("mamba_rms_norm", False):
        norm = SiLUGatedGroupRMSNorm.Config(
            normalized_shape=inner,
            eps=hf["rms_norm_eps"],
            num_groups=groups,
            norm_before_gate=hf.get("mamba_norm_before_gate", True),
            param_init=_NORM_INIT,
            sharding_config=_replicated("weight"),
        )
    limit = hf.get("time_step_limit") or (0.0, math.inf)
    x_layout = residual_activation_placement(enable_sp=False)
    params = ("dt_bias", "A_log", "D")
    return FalconH1Mamba.Config(
        inner_dim=inner,
        num_heads=heads,
        head_dim=head_dim,
        state_size=state,
        n_groups=groups,
        conv_kernel=kernel,
        chunk_size=hf.get("mamba_chunk_size", 256),
        in_multiplier=hf.get("ssm_in_multiplier", 1.0),
        section_multipliers=tuple(hf.get("ssm_multipliers") or [1.0] * 5),
        time_step_limit=(float(limit[0]), float(limit[1])),
        in_proj=linear(dim, inner + conv_dim + heads),
        conv1d=Conv1d.Config(
            in_channels=conv_dim,
            out_channels=conv_dim,
            kernel_size=kernel,
            padding=kernel - 1,
            groups=conv_dim,
            bias=conv_bias,
            param_init=conv_init,
            sharding_config=_replicated(*conv_init),
        ),
        norm=norm,
        out_proj=linear(inner, dim),
        param_init={"dt_bias": nn.init.ones_, "A_log": _init_a_log, "D": nn.init.ones_},
        # The mixer runs on local tensors: SPMD types are checked at its boundary.
        sharding_config=ShardingConfig(
            state_shardings={name: dense_param_placement(tp=spmd.I) for name in params},
            input_shardings={"x_TD": x_layout, "positions_T": token_id_placement()},
            output_shardings=x_layout,
            local_spmd=True,
        ),
    )


def make_model_config(
    hf: dict[str, Any],
    attn_backend: str = "flex",
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> FalconH1Model.Config:
    """``hf`` is the content of a Falcon-H1 config.json."""
    if hf.get("hidden_act", "silu") != "silu":
        raise NotImplementedError("Only SiLU is supported.")
    if hf.get("attention_dropout", 0.0):
        raise NotImplementedError("Attention dropout is not supported.")
    for name in ("attention_bias", "mlp_bias", "projectors_bias", "mamba_proj_bias"):
        if hf.get(name, False):
            raise NotImplementedError(f"{name}=True is not supported.")
    rope = hf.get("rope_parameters") or hf.get("rope_scaling") or {}
    if rope.get("rope_type", "default") != "default":
        raise NotImplementedError(f"Unsupported RoPE: {rope}")
    theta = rope.get("rope_theta", hf.get("rope_theta"))

    dim, vocab = hf["hidden_size"], hf["vocab_size"]
    n_heads = hf["num_attention_heads"]
    head_dim = hf.get("head_dim") or dim // n_heads
    std, pad = hf.get("initializer_range", 0.02), hf.get("pad_token_id", 0)
    gate_mult, down_mult = hf.get("mlp_multipliers") or (1.0, 1.0)
    enable_sp = parallelism.enable_sequence_parallel
    normal: dict[str, Any] = {"weight": partial(nn.init.normal_, std=std)}
    norm_sharding = norm_sharding_config(enable_sp=enable_sp)

    def norm() -> RMSNorm.Config:
        return RMSNorm.Config(
            normalized_shape=dim,
            eps=hf["rms_norm_eps"],
            param_init=_NORM_INIT,
            sharding_config=norm_sharding,
        )

    def extend(cls, base, **kwargs):
        fields: dict[str, Any] = {
            f: getattr(base, f) for f in base.__dataclass_fields__ if f[0] != "_"
        }
        return cls.Config(**fields, **kwargs)

    layers = []
    for _ in range(hf["num_hidden_layers"]):
        gqa = make_gqa_config(
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=hf["num_key_value_heads"],
            head_dim=head_dim,
            wqkv_param_init=normal,
            wo_param_init=normal,
            inner_attention=get_attention_config(attn_backend),
            rope=CosSinRoPE.Config(
                dim=head_dim,
                max_context_length=seq_len,
                # pyrefly: ignore [bad-argument-type]
                theta=theta,
            ),
            enable_sp=enable_sp,
        )
        ffn = make_ffn_config(
            dim=dim,
            hidden_dim=hf["intermediate_size"],
            w13_param_init=normal,
            w2_param_init=normal,
            enable_sp=enable_sp,
        )
        layers.append(
            FalconH1TransformerBlock.Config(
                attention=extend(
                    FalconH1Attention,
                    gqa,
                    key_multiplier=hf.get("key_multiplier", 1.0),
                ),
                mamba=_mamba_config(hf, std=std),
                feed_forward=extend(
                    FalconH1FeedForward,
                    ffn,
                    gate_multiplier=gate_mult,
                    down_multiplier=down_mult,
                ),
                attention_norm=norm(),
                ffn_norm=norm(),
                attention_in_multiplier=hf.get("attention_in_multiplier", 1.0),
                attention_out_multiplier=hf.get("attention_out_multiplier", 1.0),
                ssm_out_multiplier=hf.get("ssm_out_multiplier", 1.0),
            )
        )

    return FalconH1Model.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab,
        tok_embeddings=FalconH1Embedding.Config(
            num_embeddings=vocab,
            embedding_dim=dim,
            padding_idx=pad,
            multiplier=hf.get("embedding_multiplier", 1.0),
            param_init={"weight": partial(_init_embedding, std=std, pad_token_id=pad)},
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=norm(),
        lm_head=FalconH1LMHead.Config(
            in_features=dim,
            out_features=vocab,
            multiplier=hf.get("lm_head_multiplier", 1.0),
            param_init=normal,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
        enable_weight_tying=hf.get("tie_word_embeddings", False),
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> FalconH1Model.Config:
    """Settings come from ``hf_assets_path``/config.json."""
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"Unknown Falcon-H1 flavor {flavor!r}; known: {MODEL_FLAVORS}")
    if hf_assets_path is None:
        raise ValueError(
            f"Falcon-H1 {flavor} reads its settings from config.json: "
            "pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        hf = json.load(f)
    max_context_len = hf["max_position_embeddings"]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )
    return make_model_config(
        hf, attn_backend, seq_len=context_len, parallelism=parallelism
    )
