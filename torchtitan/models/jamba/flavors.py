# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Jamba flavors. Every setting is read from the checkpoint's config.json."""

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import spmd_types as spmd
import torch
import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common import Conv1d, Linear, VocabParallelEmbedding
from torchtitan.models.common.activation import Softmax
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
from torchtitan.models.common.hf_dtype_moe import make_hf_dtype_moe_config
from torchtitan.models.common.norm import InputDtypeRMSNorm

from .mamba import JambaMamba
from .model import JambaAttentionBlock, JambaMambaBlock, JambaModel

__all__ = ["MODEL_FLAVORS", "build_model_config", "make_model_config"]

MODEL_FLAVORS = ("3B", "Mini")

_NORM_INIT: dict[str, Callable] = {"weight": nn.init.ones_}


def _init_a_log(a_log: torch.Tensor) -> None:
    """log(1 .. state_size) in every row (S4D real initialization)."""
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


def _mamba_config(hf: dict[str, Any], *, std: float) -> JambaMamba.Config:
    dim = hf["hidden_size"]
    inner = hf["mamba_expand"] * dim
    state, rank, kernel = hf["mamba_d_state"], hf["mamba_dt_rank"], hf["mamba_d_conv"]
    normal = partial(nn.init.normal_, std=std)

    def linear(i: int, o: int, *, bias: bool = False) -> Linear.Config:
        init: dict[str, Any] = {"weight": normal}
        if bias:
            init["bias"] = nn.init.zeros_
        return Linear.Config(
            in_features=i,
            out_features=o,
            bias=bias,
            param_init=init,
            sharding_config=_replicated(*init),
        )

    def norm(size: int) -> InputDtypeRMSNorm.Config:
        return InputDtypeRMSNorm.Config(
            cast_output=False,
            normalized_shape=size,
            eps=hf["rms_norm_eps"],
            param_init=_NORM_INIT,
            sharding_config=_replicated("weight"),
        )

    conv_init: dict[str, Any] = {"weight": normal}
    if hf["mamba_conv_bias"]:
        conv_init["bias"] = nn.init.zeros_
    x_layout = residual_activation_placement(enable_sp=False)
    return JambaMamba.Config(
        inner_dim=inner,
        state_size=state,
        conv_kernel=kernel,
        dt_rank=rank,
        in_proj=linear(dim, 2 * inner, bias=hf["mamba_proj_bias"]),
        conv1d=Conv1d.Config(
            in_channels=inner,
            out_channels=inner,
            kernel_size=kernel,
            padding=kernel - 1,
            groups=inner,
            bias=hf["mamba_conv_bias"],
            param_init=conv_init,
            sharding_config=_replicated(*conv_init),
        ),
        x_proj=linear(inner, rank + 2 * state),
        dt_proj=linear(rank, inner, bias=True),
        dt_norm=norm(rank),
        b_norm=norm(state),
        c_norm=norm(state),
        out_proj=linear(inner, dim, bias=hf["mamba_proj_bias"]),
        param_init={"A_log": _init_a_log, "D": nn.init.ones_},
        # The mixer runs on local tensors: SPMD types are checked at its boundary.
        sharding_config=ShardingConfig(
            state_shardings={
                name: dense_param_placement(tp=spmd.I) for name in ("A_log", "D")
            },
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
) -> JambaModel.Config:
    """``hf`` is the content of a Jamba config.json."""
    if hf["hidden_act"] != "silu" or hf.get("sliding_window") is not None:
        raise NotImplementedError("Only SiLU and full causal attention are supported.")
    if hf.get("attention_dropout", 0.0) != 0.0:
        raise NotImplementedError("Attention dropout is not supported.")

    dim, vocab = hf["hidden_size"], hf["vocab_size"]
    std, pad = hf["initializer_range"], hf["pad_token_id"]
    enable_sp = parallelism.enable_sequence_parallel
    normal: dict[str, Any] = {"weight": partial(nn.init.normal_, std=std)}
    norm_sharding = norm_sharding_config(enable_sp=enable_sp)

    def norm() -> InputDtypeRMSNorm.Config:
        return InputDtypeRMSNorm.Config(
            cast_output=False,
            normalized_shape=dim,
            eps=hf["rms_norm_eps"],
            param_init=_NORM_INIT,
            sharding_config=norm_sharding,
        )

    num_experts = hf.get("num_experts", 1)

    def ffn(index: int):
        # HF JambaConfig.layers_num_experts.
        if num_experts > 1 and (
            index % hf["expert_layer_period"] == hf["expert_layer_offset"]
        ):
            return make_hf_dtype_moe_config(
                dim=dim,
                hidden_dim=hf["intermediate_size"],
                num_experts=num_experts,
                top_k=hf["num_experts_per_tok"],
                score_func=Softmax.Config(),
                route_norm=False,
                initializer_range=std,
                enable_sp=enable_sp,
            )
        return make_ffn_config(
            dim=dim,
            hidden_dim=hf["intermediate_size"],
            w13_param_init=normal,
            w2_param_init=normal,
            enable_sp=enable_sp,
        )

    layers = []
    for i in range(hf["num_hidden_layers"]):
        # HF JambaConfig.layers_block_type.
        if i % hf["attn_layer_period"] == hf["attn_layer_offset"]:
            layers.append(
                JambaAttentionBlock.Config(
                    attention=make_gqa_config(
                        dim=dim,
                        n_heads=hf["num_attention_heads"],
                        n_kv_heads=hf["num_key_value_heads"],
                        wqkv_param_init=normal,
                        wo_param_init=normal,
                        inner_attention=get_attention_config(attn_backend),
                        rope=None,
                        enable_sp=enable_sp,
                    ),
                    feed_forward=ffn(i),
                    attention_norm=norm(),
                    ffn_norm=norm(),
                )
            )
        else:
            layers.append(
                # pyrefly: ignore [bad-argument-type]
                JambaMambaBlock.Config(
                    mamba=_mamba_config(hf, std=std),
                    feed_forward=ffn(i),
                    mamba_norm=norm(),
                    ffn_norm=norm(),
                )
            )

    return JambaModel.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab,
            embedding_dim=dim,
            padding_idx=pad,
            param_init={"weight": partial(_init_embedding, std=std, pad_token_id=pad)},
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=norm(),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab,
            param_init=normal,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
        enable_weight_tying=hf["tie_word_embeddings"],
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> JambaModel.Config:
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"Unknown Jamba flavor {flavor!r}; known: {MODEL_FLAVORS}")
    if hf_assets_path is None:
        raise ValueError(
            f"Jamba {flavor} reads its settings from config.json: pass hf_assets_path"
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
