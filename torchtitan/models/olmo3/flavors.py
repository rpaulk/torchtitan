# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""OLMo 3 flavors.

Released sizes read their settings from the checkpoint's config.json.
"""

import dataclasses
import json
import math
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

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

_NORM_INIT: dict[str, Callable] = {"weight": nn.init.ones_}


def _depth_init(std: float, layer_id: int) -> dict[str, Callable]:
    return {
        "weight": partial(nn.init.trunc_normal_, std=depth_scaled_std(std, layer_id))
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
    layer_types: list[str] | None = None,
    sliding_theta: float | None = None,
    yarn_factor: float = 8.0,
    yarn_beta_fast: float = 32.0,
    yarn_beta_slow: float = 1.0,
    initializer_range: float = 0.02,
    pad_token_id: int | None = None,
) -> Olmo3Model.Config:
    """Full-attention layers use YaRN, the others a sliding window.

    ``layer_types`` defaults to every 4th layer full, and ``sliding_theta`` to ``theta``.
    """
    layer_types = layer_types or [
        "full_attention" if (i + 1) % 4 == 0 else "sliding_attention"
        for i in range(n_layers)
    ]
    linear_init: dict[str, Callable] = {
        "weight": partial(nn.init.trunc_normal_, std=initializer_range)
    }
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
    for i, kind in zip(range(n_layers), layer_types, strict=True):
        full = kind == "full_attention"
        scaling = (
            YaRNScalingConfig(
                factor=yarn_factor,
                beta_fast=yarn_beta_fast,
                beta_slow=yarn_beta_slow,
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
            wqkv_param_init=linear_init,
            wo_param_init=_depth_init(initializer_range, i),
            inner_attention=_inner_attention(
                attn_backend, None if full else sliding_window
            ),
            rope=ComplexRoPE.Config(
                dim=head_dim,
                max_context_length=seq_len,
                theta=theta if full or sliding_theta is None else sliding_theta,
                scaling=scaling,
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
                    w13_param_init=linear_init,
                    w2_param_init=_depth_init(initializer_range, i),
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
            padding_idx=pad_token_id,
            param_init={"weight": partial(nn.init.normal_, std=initializer_range)},
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=norm(dim),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=linear_init,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
    )


# Released sizes: every setting is read from the checkpoint's config.json.
_RELEASED_FLAVORS = ("7B", "32B")
MODEL_FLAVORS = _RELEASED_FLAVORS


def load_hf_config(flavor: str, hf_assets_path: str | None) -> dict[str, Any]:
    """The checkpoint's config.json."""
    if hf_assets_path is None:
        raise ValueError(
            f"OLMo 3 {flavor} reads its settings from config.json: pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        return json.load(f)


def _spec_from_hf(hf: dict[str, Any]) -> dict[str, Any]:
    """make_model_config arguments from a HF config.json."""
    # Transformers 5 saves ``rope_parameters`` per layer type; the released files
    # have ``rope_theta`` plus a ``rope_scaling`` for the full-attention layers.
    rope = hf.get("rope_parameters")
    if rope:
        full, sliding = rope["full_attention"], rope["sliding_attention"]
    else:
        sliding: dict[str, Any] = {"rope_theta": hf["rope_theta"]}
        full: dict[str, Any] = {**sliding, **hf["rope_scaling"]}
    spec: dict[str, Any] = dict(
        dim=hf["hidden_size"],
        n_layers=hf["num_hidden_layers"],
        n_heads=hf["num_attention_heads"],
        n_kv_heads=hf["num_key_value_heads"],
        hidden_dim=hf["intermediate_size"],
        vocab_size=hf["vocab_size"],
        sliding_window=hf["sliding_window"],
        layer_types=hf["layer_types"],
        theta=full["rope_theta"],
        sliding_theta=sliding["rope_theta"],
        yarn_factor=full["factor"],
        yarn_beta_fast=full["beta_fast"],
        yarn_beta_slow=full["beta_slow"],
        yarn_original_seq_len=full["original_max_position_embeddings"],
        norm_eps=hf["rms_norm_eps"],
        initializer_range=hf["initializer_range"],
        pad_token_id=hf["pad_token_id"],
    )
    # The model derives YaRN's attention factor from ``factor``.
    derived = YaRNScalingConfig(factor=full["factor"]).attention_factor()
    if not math.isclose(full.get("attention_factor", derived), derived):
        raise ValueError(
            f"Unsupported YaRN attention_factor {full['attention_factor']}: "
            f"factor {full['factor']} implies {derived}"
        )
    return spec


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "varlen",
    hf_assets_path: str | None = None,
) -> Olmo3Model.Config:
    """Settings come from ``hf_assets_path``/config.json."""
    if flavor not in _RELEASED_FLAVORS:
        raise ValueError(f"Unknown OLMo 3 flavor {flavor}: {_RELEASED_FLAVORS}")
    if parallelism.tensor_parallel_degree > 1:
        raise ValueError(
            "OLMo 3 normalizes Q and K across all heads, which tensor "
            "parallelism would split. Use FSDP."
        )
    hf = load_hf_config(flavor, hf_assets_path)
    max_context_len = hf["max_position_embeddings"]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )
    return make_model_config(
        attn_backend,
        seq_len=context_len,
        parallelism=parallelism,
        **_spec_from_hf(hf),
    )
