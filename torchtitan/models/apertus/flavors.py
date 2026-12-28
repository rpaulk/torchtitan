# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Apertus flavors (values from the released config.json)."""

import math
from functools import partial

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import ComplexRoPE, Linear, RMSNorm, VocabParallelEmbedding
from torchtitan.models.common.config_utils import get_attention_config, make_gqa_config
from torchtitan.models.common.decoder_sharding import (
    feed_forward_sharding_config,
    lm_head_sharding_config,
    norm_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.param_init import depth_scaled_std
from torchtitan.models.common.rope import Llama3ScalingConfig

from .model import ApertusModel, ApertusTransformerBlock, XIELUFeedForward

__all__ = ["MODEL_FLAVORS", "build_model_config", "make_model_config"]

_STD = 0.02
_LINEAR_INIT = {"weight": partial(nn.init.trunc_normal_, std=_STD)}
_NORM_INIT = {"weight": nn.init.ones_}
_PAD_ID = 3
# Inverse softplus of alpha_p=0.8 and alpha_n - beta=0.3.
_XIELU_INIT = {
    "alpha_p": partial(nn.init.constant_, val=math.log(math.expm1(0.8))),
    "alpha_n": partial(nn.init.constant_, val=math.log(math.expm1(0.3))),
    "beta": partial(nn.init.constant_, val=0.5),
    "eps": partial(nn.init.constant_, val=-1e-6),
}


def make_model_config(
    attn_backend: str = "varlen",
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
    dim: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    hidden_dim: int,
    vocab_size: int,
    theta: float = 12_000_000,
    norm_eps: float = 1e-5,
    original_seq_len: int = 8192,
) -> ApertusModel.Config:
    enable_sp = parallelism.enable_sequence_parallel
    norm_sharding = norm_sharding_config(enable_sp=enable_sp)

    def norm(size: int) -> RMSNorm.Config:
        return RMSNorm.Config(
            normalized_shape=size,
            eps=norm_eps,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding,
        )

    rope = ComplexRoPE.Config(
        dim=dim // n_heads,
        max_context_length=seq_len,
        theta=theta,
        scaling=Llama3ScalingConfig(original_max_position_embeddings=original_seq_len),
    )
    layers = []
    for i in range(n_layers):
        depth = {
            "weight": partial(nn.init.trunc_normal_, std=depth_scaled_std(_STD, i))
        }
        layers.append(
            ApertusTransformerBlock.Config(
                attention=make_gqa_config(
                    dim=dim,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    wqkv_param_init=_LINEAR_INIT,
                    wo_param_init=depth,
                    inner_attention=get_attention_config(attn_backend),
                    rope=rope,
                    qk_norm=norm(dim // n_heads),
                    enable_sp=enable_sp,
                ),
                attention_norm=norm(dim),
                ffn_norm=norm(dim),
                feed_forward=XIELUFeedForward.Config(
                    w1=Linear.Config(
                        in_features=dim, out_features=hidden_dim, param_init=_LINEAR_INIT
                    ),
                    w2=Linear.Config(
                        in_features=hidden_dim, out_features=dim, param_init=depth
                    ),
                    param_init=_XIELU_INIT,
                    sharding_config=feed_forward_sharding_config(enable_sp=enable_sp),
                ),
            )
        )
    return ApertusModel.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            padding_idx=_PAD_ID,
            param_init={"weight": partial(nn.init.normal_, std=_STD)},
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=norm(dim),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_LINEAR_INIT,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
    )


MODEL_FLAVORS = {
    "8B": (
        partial(
            make_model_config,
            dim=4096,
            n_layers=32,
            n_heads=32,
            n_kv_heads=8,
            hidden_dim=21504,
            vocab_size=131072,
        ),
        65536,
    ),
}


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "varlen",
) -> ApertusModel.Config:
    get_config, max_context_len = MODEL_FLAVORS[flavor]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )
    return get_config(attn_backend, seq_len=context_len, parallelism=parallelism)
