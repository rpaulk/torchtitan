# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Rnj-1 flavors. Every model setting is read from the checkpoint's config.json."""

import json
import math
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import VocabParallelEmbedding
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
from torchtitan.models.common.param_init import skip_param_init
from torchtitan.models.common.rope import YaRNScalingConfig
from torchtitan.models.gemma4.model import GeluTanhGLU, Gemma4LMHead

from .model import (
    ChunkedFlexInnerAttention,
    Gemma3RMSNorm,
    Rnj1Model,
    Rnj1RoPE,
    Rnj1TransformerBlock,
)

__all__ = ["MODEL_FLAVORS", "build_model_config"]

MODEL_FLAVORS = ("8B", "1.5-8B")

_NORM_INIT: dict[str, Callable] = {
    "weight": nn.init.zeros_
}  # the weight is an offset from one
_FULL = "full_attention"
_CHUNKED = "chunked_attention"


def _load_config(flavor: str, hf_assets_path: str | None) -> dict[str, Any]:
    if hf_assets_path is None:
        raise ValueError(
            f"Rnj-1 {flavor} reads its settings from config.json: pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        config = json.load(f)
    unsupported: dict[str, Any] = {
        "model_type": config["model_type"] != "gemma3_text",
        "hidden_activation": config["hidden_activation"] != "gelu_pytorch_tanh",
        "attention_bias": config.get("attention_bias", False),
        "attn_logit_softcapping": config.get("attn_logit_softcapping") is not None,
        "use_bidirectional_attention": config.get("use_bidirectional_attention", False),
    }
    if bad := [name for name, is_bad in unsupported.items() if is_bad]:
        raise ValueError(f"Rnj-1 does not support these config.json values: {bad}")
    return config


def _layer_types(flavor: str, config: dict[str, Any]) -> list[str]:
    """As HF Gemma 3 derives them: ``layer_types``, else ``sliding_window_pattern``."""
    types = config.get("layer_types")
    if types is None:
        pattern = config.get("sliding_window_pattern", 6)
        types = [
            "sliding_attention" if (i + 1) % pattern else _FULL
            for i in range(config["num_hidden_layers"])
        ]
    if len(types) != config["num_hidden_layers"] or set(types) - {_FULL, _CHUNKED}:
        raise ValueError(f"Unsupported layer types for Rnj-1: {sorted(set(types))}")
    if (_CHUNKED in types) != flavor.startswith("1.5"):
        raise ValueError(f"The checkpoint is not Rnj-1 flavor {flavor}")
    return types


def _rope(
    config: dict[str, Any], layer_type: str, *, head_dim: int, context_len: int
) -> Rnj1RoPE.Config:
    params = config.get("rope_parameters") or {}
    # Released Rnj-1 keeps the full-attention scaling in rope_scaling.
    params = params.get(layer_type) or config.get("rope_scaling") or params
    theta = params.get("rope_theta") or config["rope_theta"]
    if params.get("rope_type") != "yarn":
        raise ValueError(f"Rnj-1 expects YaRN RoPE, got {params}")
    factor = params["factor"]
    # HF reads "attention_factor" only. Rnj-1's config says "attn_factor", which
    # HF ignores, so the factor follows from the YaRN formula there.
    magnitude = params.get("attention_factor") or 0.1 * math.log(factor) + 1.0
    return Rnj1RoPE.Config(
        dim=head_dim,
        max_context_length=context_len,
        theta=theta,
        magnitude=magnitude,
        scaling=YaRNScalingConfig(
            factor=factor,
            beta_fast=params.get("beta_fast") or 32.0,
            beta_slow=params.get("beta_slow") or 1.0,
            original_seq_len=params["original_max_position_embeddings"],
        ),
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> Rnj1Model.Config:
    """``attn_backend`` is for the global layers; block-local ones use FlexAttention."""
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"Unknown Rnj-1 flavor {flavor!r}: {MODEL_FLAVORS}")
    config = _load_config(flavor, hf_assets_path)
    types = _layer_types(flavor, config)
    max_context_len = config["max_position_embeddings"]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )

    dim = config["hidden_size"]
    vocab_size = config["vocab_size"]
    n_heads = config["num_attention_heads"]
    head_dim = config["head_dim"]
    if config["query_pre_attn_scalar"] != head_dim:
        raise ValueError("Rnj-1 expects query_pre_attn_scalar == head_dim")
    eps = config["rms_norm_eps"]
    enable_sp = parallelism.enable_sequence_parallel
    std = config["initializer_range"]
    linear_init: dict[str, Callable] = {
        "weight": partial(nn.init.trunc_normal_, std=std)
    }

    def norm(size: int, *, sharded: bool = True) -> Gemma3RMSNorm.Config:
        return Gemma3RMSNorm.Config(
            normalized_shape=size,
            eps=eps,
            param_init=_NORM_INIT,
            sharding_config=(
                norm_sharding_config(enable_sp=enable_sp) if sharded else None
            ),
        )

    layers = []
    for layer_type in types:
        if layer_type == _FULL:
            inner_attention = get_attention_config(attn_backend)
        else:
            inner_attention = ChunkedFlexInnerAttention.Config(
                chunk_size=config["sliding_window"] // 2
            )
        ffn = make_ffn_config(
            dim=dim,
            hidden_dim=config["intermediate_size"],
            w13_param_init=linear_init,
            w2_param_init=linear_init,
            enable_sp=enable_sp,
        )
        ffn.activation_fn = GeluTanhGLU.Config()
        layers.append(
            Rnj1TransformerBlock.Config(
                attention_norm=norm(dim),
                post_attention_norm=norm(dim),
                ffn_norm=norm(dim),
                post_ffn_norm=norm(dim),
                attention=make_gqa_config(
                    dim=dim,
                    n_heads=n_heads,
                    n_kv_heads=config["num_key_value_heads"],
                    head_dim=head_dim,
                    wqkv_param_init=linear_init,
                    wo_param_init=linear_init,
                    inner_attention=inner_attention,
                    rope=_rope(
                        config,
                        layer_type,
                        head_dim=head_dim,
                        context_len=context_len,
                    ),
                    qk_norm=norm(head_dim, sharded=False),
                    enable_sp=enable_sp,
                ),
                feed_forward=ffn,
            )
        )

    embedding = VocabParallelEmbedding.Config(
        num_embeddings=vocab_size,
        embedding_dim=dim,
        # Tied to lm_head, which initializes the shared weight.
        param_init={"weight": skip_param_init},
        sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
    )
    return Rnj1Model.Config(
        max_context_length=context_len,
        dim=dim,
        vocab_size=vocab_size,
        enable_weight_tying=True,
        tok_embeddings=embedding,
        norm=norm(dim),
        lm_head=Gemma4LMHead.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init={"weight": partial(nn.init.normal_, std=std)},
            softcapping=config.get("final_logit_softcapping"),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
    )
