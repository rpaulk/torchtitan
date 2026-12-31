# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""AFM flavors: every setting is read from the checkpoint's config.json."""

import json
import math
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import (
    ColumnParallelLinear,
    Linear,
    RowParallelLinear,
    VocabParallelEmbedding,
)
from torchtitan.models.common.config_utils import get_attention_config, make_gqa_config
from torchtitan.models.common.decoder_sharding import (
    colwise_sharding_config,
    feed_forward_sharding_config,
    lm_head_sharding_config,
    norm_sharding_config,
    residual_activation_placement,
    rowwise_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.norm import InputDtypeRMSNorm

from .model import AFMModel, AFMRoPE, AFMTransformerBlock, ReLU2FeedForward

__all__ = ["MODEL_FLAVORS", "build_model_config", "make_model_config"]

# Released sizes: every setting is read from the checkpoint's config.json.
MODEL_FLAVORS = ("4.5B",)


def _check_supported(hf: dict[str, Any], rope_type: str) -> None:
    """Reject config.json settings this port would otherwise silently ignore."""
    unsupported: dict[str, Any] = {
        "attention_bias": hf.get("attention_bias", False),
        "mlp_bias": hf.get("mlp_bias", False),
        "attention_dropout": hf.get("attention_dropout", 0.0),
        "hidden_act": hf.get("hidden_act", "relu2") != "relu2",
        "rope_type": rope_type not in ("default", "yarn"),
    }
    if bad := [name for name, value in unsupported.items() if value]:
        raise NotImplementedError(f"Unsupported AFM config settings: {bad}")


def _rope_config(hf: dict[str, Any], *, head_dim: int, seq_len: int) -> AFMRoPE.Config:
    """Resolve the RoPE settings as transformers does."""
    # The released file has ``rope_scaling``; transformers 5 saves ``rope_parameters``.
    rope = hf.get("rope_scaling") or hf.get("rope_parameters") or {}
    rope_type = rope.get("rope_type", rope.get("type", "default"))
    # pyrefly: ignore [bad-argument-type]
    _check_supported(hf, rope_type)
    kwargs: dict[str, Any] = {}
    if rope_type == "yarn":
        original = hf.get("original_max_position_embeddings") or rope.get(
            "original_max_position_embeddings", hf["max_position_embeddings"]
        )
        factor = rope["factor"]
        if factor is None:
            factor = hf["max_position_embeddings"] / original
        attention_factor = rope.get("attention_factor")
        if attention_factor is None:

            def mscale(value: float = 1.0) -> float:
                return 1.0 if factor <= 1 else 0.1 * value * math.log(factor) + 1.0

            if rope.get("mscale") and rope.get("mscale_all_dim"):
                attention_factor = mscale(rope["mscale"]) / mscale(
                    rope["mscale_all_dim"]
                )
            else:
                attention_factor = mscale()
        kwargs: dict[str, Any] = dict(
            yarn_factor=factor,
            original_max_position_embeddings=original,
            beta_fast=rope.get("beta_fast") or 32,
            beta_slow=rope.get("beta_slow") or 1,
            truncate=rope.get("truncate", True),
            yarn_attention_factor=attention_factor,
        )
    return AFMRoPE.Config(
        dim=head_dim,
        max_context_length=seq_len,
        # pyrefly: ignore [bad-argument-type]
        theta=rope.get("rope_theta", hf.get("rope_theta", 10000.0)),
        **kwargs,
    )


def make_model_config(
    hf: dict[str, Any],
    attn_backend: str = "flex",
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> AFMModel.Config:
    """Build the model config from the contents of a HF Arcee config.json."""
    dim = hf["hidden_size"]
    hidden_dim = hf["intermediate_size"]
    n_heads = hf["num_attention_heads"]
    n_kv_heads = hf.get("num_key_value_heads") or n_heads
    head_dim = hf.get("head_dim") or dim // n_heads
    vocab_size = hf["vocab_size"]
    # HF draws every linear and embedding weight from N(0, initializer_range).
    init: dict[str, Callable] = {
        "weight": partial(nn.init.normal_, std=hf["initializer_range"])
    }

    enable_sp = parallelism.enable_sequence_parallel
    norm = InputDtypeRMSNorm.Config(
        normalized_shape=dim,
        eps=hf["rms_norm_eps"],
        param_init={"weight": nn.init.ones_},
        sharding_config=norm_sharding_config(enable_sp=enable_sp),
    )
    layout = residual_activation_placement(enable_sp=enable_sp)
    rope = _rope_config(hf, head_dim=head_dim, seq_len=seq_len)
    layer = AFMTransformerBlock.Config(
        attention=make_gqa_config(
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            wqkv_param_init=init,
            wo_param_init=init,
            inner_attention=get_attention_config(attn_backend),
            rope=rope,
            enable_sp=enable_sp,
        ),
        attention_norm=norm,
        ffn_norm=norm,
        feed_forward=ReLU2FeedForward.Config(
            w1=ColumnParallelLinear.Config(
                in_features=dim,
                out_features=hidden_dim,
                param_init=init,
                sharding_config=colwise_sharding_config(input_layout=layout),
            ),
            w2=RowParallelLinear.Config(
                in_features=hidden_dim,
                out_features=dim,
                param_init=init,
                sharding_config=rowwise_sharding_config(output_layout=layout),
            ),
            sharding_config=feed_forward_sharding_config(enable_sp=enable_sp),
        ),
    )
    return AFMModel.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        enable_weight_tying=hf.get("tie_word_embeddings", False),
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            padding_idx=hf.get("pad_token_id"),
            param_init=init,
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=norm,
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=init,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=[layer] * hf["num_hidden_layers"],
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> AFMModel.Config:
    """Build ``flavor`` from ``hf_assets_path``/config.json."""
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"Unknown AFM flavor {flavor!r}: {tuple(MODEL_FLAVORS)}")
    if hf_assets_path is None:
        raise ValueError(
            f"AFM {flavor} reads its settings from config.json: pass hf_assets_path"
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
