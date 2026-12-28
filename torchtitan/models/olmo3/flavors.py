# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""OLMo 3 flavors (values from the released config.json files)."""

import dataclasses
from functools import partial

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import (
    ComplexRoPE,
    Linear,
    RMSNorm,
    VocabParallelEmbedding,
)
from torchtitan.models.common.attention import (
    FlexInnerAttention,
    SlidingWindowFlexInnerAttention,
    SlidingWindowVarlenInnerAttention,
)
from torchtitan.models.common.config_utils import (
    get_attention_config,
    make_ffn_config,
    make_gqa_config,
)
from torchtitan.models.common.decoder_sharding import (
    lm_head_sharding_config,
    norm_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.param_init import depth_scaled_std
from torchtitan.models.common.rope import YaRNScalingConfig

from .model import Olmo3Attention, Olmo3Model, Olmo3TransformerBlock

__all__ = ["MODEL_FLAVORS", "build_model_config", "make_model_config"]

_INIT_STD = 0.02
_LINEAR_INIT = {"weight": partial(nn.init.trunc_normal_, std=_INIT_STD)}
_NORM_INIT = {"weight": nn.init.ones_}


def _depth_init(layer_id: int):
    return {
        "weight": partial(
            nn.init.trunc_normal_, std=depth_scaled_std(_INIT_STD, layer_id)
        )
    }


def _inner_attention(backend: str, window: int | None):
    inner = get_attention_config(backend)
    if window is None:
        return inner
    if isinstance(inner, FlexInnerAttention.Config):
        return SlidingWindowFlexInnerAttention.Config(
            block_size=inner.block_size,
            kernel_options=inner.kernel_options,
            sliding_window_size=window,
        )
    return SlidingWindowVarlenInnerAttention.Config(
        **{f.name: getattr(inner, f.name) for f in dataclasses.fields(inner)},
        sliding_window_size=window,
    )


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
    sliding_window: int = 4096,
    yarn_original_seq_len: int = 8192,
    theta: float = 500000,
    norm_eps: float = 1e-6,
) -> Olmo3Model.Config:
    """Every 4th layer attends fully with YaRN; the rest use a sliding window."""
    enable_sp = parallelism.enable_sequence_parallel
    head_dim = dim // n_heads
    norm_sharding = norm_sharding_config(enable_sp=enable_sp)

    def norm(size: int, sharding=norm_sharding) -> RMSNorm.Config:
        return RMSNorm.Config(
            normalized_shape=size,
            eps=norm_eps,
            param_init=_NORM_INIT,
            sharding_config=sharding,
        )

    layers = []
    for i in range(n_layers):
        full = (i + 1) % 4 == 0
        scaling = (
            YaRNScalingConfig(
                factor=8.0,
                beta_fast=32.0,
                beta_slow=1.0,
                original_seq_len=yarn_original_seq_len,
                truncate=True,
            )
            if full
            else None
        )
        gqa = make_gqa_config(
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            wqkv_param_init=_LINEAR_INIT,
            wo_param_init=_depth_init(i),
            inner_attention=_inner_attention(
                attn_backend, None if full else sliding_window
            ),
            rope=ComplexRoPE.Config(
                dim=head_dim, max_context_length=seq_len, theta=theta, scaling=scaling
            ),
            enable_sp=enable_sp,
        )
        layers.append(
            Olmo3TransformerBlock.Config(
                attention=Olmo3Attention.Config(
                    **{
                        f.name: getattr(gqa, f.name)
                        for f in dataclasses.fields(gqa)
                        if f.init
                    },
                    all_heads_q_norm=norm(
                        n_heads * head_dim, norm_sharding_config(enable_sp=False)
                    ),
                    all_heads_k_norm=norm(
                        n_kv_heads * head_dim, norm_sharding_config(enable_sp=False)
                    ),
                ),
                attention_norm=norm(dim),
                ffn_norm=norm(dim),
                feed_forward=make_ffn_config(
                    dim=dim,
                    hidden_dim=hidden_dim,
                    w13_param_init=_LINEAR_INIT,
                    w2_param_init=_depth_init(i),
                    enable_sp=enable_sp,
                ),
            )
        )

    return Olmo3Model.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init={"weight": partial(nn.init.normal_, std=_INIT_STD)},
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
    "7B": (
        partial(
            make_model_config,
            dim=4096,
            n_layers=32,
            n_heads=32,
            n_kv_heads=32,
            hidden_dim=11008,
            vocab_size=100278,
        ),
        65536,
    ),
    "32B": (
        partial(
            make_model_config,
            dim=5120,
            n_layers=64,
            n_heads=40,
            n_kv_heads=8,
            hidden_dim=27648,
            vocab_size=100278,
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
) -> Olmo3Model.Config:
    get_config, max_context_len = MODEL_FLAVORS[flavor]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )
    return get_config(attn_backend, seq_len=context_len, parallelism=parallelism)
