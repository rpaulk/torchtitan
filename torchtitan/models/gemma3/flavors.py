# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma 3 flavors. Released sizes read their settings from config.json, with
transformers' ``Gemma3TextConfig`` defaults for what it leaves out."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Any

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common import (
    ColumnParallelLinear,
    Linear,
    RowParallelLinear,
    VocabParallelEmbedding,
)
from torchtitan.models.common.attention import (
    FlexInnerAttention,
    SlidingWindowFlexInnerAttention,
)
from torchtitan.models.common.decoder_sharding import (
    colwise_sharding_config,
    feed_forward_sharding_config,
    gqa_attention_sharding_config,
    head_norm_sharding_config,
    inner_attention_local_spmd_sharding_config,
    lm_head_sharding_config,
    norm_sharding_config,
    residual_activation_placement,
    rope_cache_sharding_config,
    rowwise_sharding_config,
    stacked_colwise_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.gemma4.flavors import _init_embedding, _linear
from torchtitan.models.gemma4.model import (
    GeluTanhGLU,
    Gemma4GateUpLinear,
    Gemma4LMHead,
    Gemma4QKVLinear,
    Gemma4SDPAInnerAttention,
    GLOBAL,
    SLIDING,
)
from torchtitan.models.gemma4.sharding import (
    replicate_kv_heads,
    replicated_kv_inner_attention_sharding_config,
    unsharded_module_sharding_config,
    unsharded_state_sharding_config,
)

from .model import (
    Gemma3Attention,
    Gemma3Model,
    Gemma3RMSNorm,
    Gemma3RoPE,
    Gemma3TransformerBlock,
)

__all__ = ["MODEL_FLAVORS", "build_model_config"]

_RELEASED_FLAVORS = ("27b",)
MODEL_FLAVORS = ("debugmodel", *_RELEASED_FLAVORS)

# transformers Gemma3TextConfig defaults.
_HF_DEFAULTS: dict[str, Any] = dict(
    vocab_size=262208,
    hidden_size=2304,
    intermediate_size=9216,
    num_hidden_layers=26,
    num_attention_heads=8,
    num_key_value_heads=4,
    head_dim=256,
    hidden_activation="gelu_pytorch_tanh",
    max_position_embeddings=131072,
    initializer_range=0.02,
    rms_norm_eps=1e-6,
    pad_token_id=0,
    query_pre_attn_scalar=256,
    sliding_window=4096,
    sliding_window_pattern=6,
    rope_theta=1_000_000.0,
    rope_local_base_freq=10_000.0,
    final_logit_softcapping=None,
    attn_logit_softcapping=None,
    attention_bias=False,
    attention_dropout=0.0,
    use_bidirectional_attention=False,
)

_DEBUG = dict(
    vocab_size=2048,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=6,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    query_pre_attn_scalar=24,
    sliding_window=8,
    sliding_window_pattern=3,
    max_position_embeddings=4096,
    rope_scaling={"rope_type": "linear", "factor": 8.0},
)


def load_hf_config(flavor: str, hf_assets_path: str | None) -> dict[str, Any]:
    """The checkpoint's config.json."""
    if hf_assets_path is None:
        raise ValueError(
            f"Gemma 3 {flavor} reads its settings from config.json: pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        return json.load(f)


def _rope_by_type(text: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Theta and linear factor of the global and sliding layers."""
    rope = text.get("rope_parameters") or {}
    if "full_attention" in rope:  # transformers 5 layout
        kinds = {GLOBAL: rope["full_attention"], SLIDING: rope["sliding_attention"]}
    else:  # released layout: rope_scaling applies to the global layers
        kinds = {
            GLOBAL: {
                "rope_theta": text["rope_theta"],
                **(text.get("rope_scaling") or {}),
            },
            SLIDING: {"rope_theta": text["rope_local_base_freq"]},
        }
    out = {}
    for kind, params in kinds.items():
        rope_type = params.get("rope_type", "default")
        if rope_type not in ("default", "linear"):
            raise ValueError(f"Gemma 3 does not support rope_type {rope_type!r}")
        out[kind] = {
            "theta": params["rope_theta"],
            "factor": params["factor"] if rope_type == "linear" else 1.0,
        }
    return out


def _make_config(
    text: dict[str, Any],
    *,
    attn_backend: str,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> Gemma3Model.Config:
    if attn_backend not in ("flex", "sdpa"):
        raise ValueError(
            f"Gemma 3 supports attn_backend 'flex' or 'sdpa', got {attn_backend!r}"
        )
    bad = [
        name
        for name, is_bad in {
            "hidden_activation": text["hidden_activation"] != "gelu_pytorch_tanh",
            "attn_logit_softcapping": text["attn_logit_softcapping"] is not None,
            "attention_bias": text["attention_bias"],
            "attention_dropout": text["attention_dropout"],
            "use_bidirectional_attention": text["use_bidirectional_attention"],
        }.items()
        if is_bad
    ]
    if bad:
        raise ValueError(f"Gemma 3 does not support these config.json values: {bad}")
    for name in ("context", "pipeline", "expert"):
        if getattr(parallelism, f"{name}_parallel_degree") > 1:
            raise ValueError(f"Gemma 3 does not support {name} parallelism")

    dim, hd = text["hidden_size"], text["head_dim"]
    n_layers = text["num_hidden_layers"]
    n_heads, kv = text["num_attention_heads"], text["num_key_value_heads"]
    tp = parallelism.tensor_parallel_degree
    if n_heads % tp != 0:
        raise ValueError(f"tensor parallel degree ({tp}) must divide {n_heads} heads")
    eps, std = text["rms_norm_eps"], text["initializer_range"]
    vocab_size, pad = text["vocab_size"], text["pad_token_id"]
    enable_sp = parallelism.enable_sequence_parallel
    residual = residual_activation_placement(enable_sp=enable_sp)
    norm_sharding = norm_sharding_config(enable_sp=enable_sp)
    linear = partial(_linear, std=std)
    embedding_init = {"weight": partial(_init_embedding, std=std, pad_token_id=pad)}
    every = text.get("_sliding_window_pattern") or text["sliding_window_pattern"]
    kinds = {"full_attention": GLOBAL, "sliding_attention": SLIDING}
    types = (
        [kinds[t] for t in text["layer_types"]]
        if text.get("layer_types")
        else [GLOBAL if (i + 1) % every == 0 else SLIDING for i in range(n_layers)]
    )
    rope = _rope_by_type(text)

    def norm(size: int, sharding_config: ShardingConfig) -> Gemma3RMSNorm.Config:
        return Gemma3RMSNorm.Config(
            normalized_shape=size,
            eps=eps,
            param_init={"weight": nn.init.zeros_},  # the scale is 1 + weight
            sharding_config=sharding_config,
        )

    replicate_kv = replicate_kv_heads(n_kv_heads=kv, tp=tp)

    def kv_linear() -> Linear.Config:
        if replicate_kv:
            return linear(
                dim,
                kv * hd,
                sharding_config=unsharded_module_sharding_config(
                    "weight", inputs=("input",), enable_sp=False
                ),
            )
        return linear(
            dim,
            kv * hd,
            cls=ColumnParallelLinear,
            sharding_config=colwise_sharding_config(input_layout=residual),
        )

    def inner_attention(kind: str):
        sharding_config = (
            replicated_kv_inner_attention_sharding_config()
            if replicate_kv
            else inner_attention_local_spmd_sharding_config()
        )
        window = text["sliding_window"] if kind == SLIDING else None
        if attn_backend == "sdpa":
            return Gemma4SDPAInnerAttention.Config(
                sliding_window_size=window, sharding_config=sharding_config
            )
        if window is None:
            return FlexInnerAttention.Config(sharding_config=sharding_config)
        return SlidingWindowFlexInnerAttention.Config(
            sliding_window_size=window, sharding_config=sharding_config
        )

    layers = []
    for kind in types:
        attention = Gemma3Attention.Config(
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=kv,
            head_dim=hd,
            query_pre_attn_scalar=text["query_pre_attn_scalar"],
            qkv=Gemma4QKVLinear.Config(
                head_dim=hd,
                replicate_kv=replicate_kv,
                wq=linear(
                    dim,
                    n_heads * hd,
                    cls=ColumnParallelLinear,
                    sharding_config=colwise_sharding_config(input_layout=residual),
                ),
                wk=kv_linear(),
                wv=kv_linear(),
            ),
            wo=linear(
                n_heads * hd,
                dim,
                cls=RowParallelLinear,
                sharding_config=rowwise_sharding_config(output_layout=residual),
            ),
            q_norm=norm(hd, head_norm_sharding_config()),
            k_norm=norm(
                hd,
                unsharded_state_sharding_config("weight", enable_sp=False)
                if replicate_kv
                else head_norm_sharding_config(),
            ),
            rope=Gemma3RoPE.Config(
                dim=hd,
                max_context_length=seq_len,
                sharding_config=rope_cache_sharding_config(),
                **rope[kind],
            ),
            inner_attention=inner_attention(kind),
            layer_type=kind,
            sharding_config=gqa_attention_sharding_config(enable_sp=enable_sp),
        )
        ffn = DenseFeedForward.Config(
            w13=linear(
                dim,
                text["intermediate_size"],
                cls=Gemma4GateUpLinear,
                sharding_config=stacked_colwise_sharding_config(input_layout=residual),
            ),
            w2=linear(
                text["intermediate_size"],
                dim,
                cls=RowParallelLinear,
                sharding_config=rowwise_sharding_config(output_layout=residual),
            ),
            activation_fn=GeluTanhGLU.Config(),
            sharding_config=feed_forward_sharding_config(enable_sp=enable_sp),
        )
        layers.append(
            Gemma3TransformerBlock.Config(
                attention=attention,
                feed_forward=ffn,
                attention_norm=norm(dim, norm_sharding),
                post_attention_norm=norm(dim, norm_sharding),
                ffn_norm=norm(dim, norm_sharding),
                post_ffn_norm=norm(dim, norm_sharding),
            )
        )

    return Gemma3Model.Config(
        dim=dim,
        vocab_size=vocab_size,
        max_context_length=seq_len,
        enable_weight_tying=True,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            padding_idx=pad,
            param_init=embedding_init,
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=norm(dim, norm_sharding),
        lm_head=Gemma4LMHead.Config(
            in_features=dim,
            out_features=vocab_size,
            # Tied to the token embedding, so it must not undo its init.
            param_init=embedding_init,
            softcapping=text["final_logit_softcapping"],
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> Gemma3Model.Config:
    flavor = flavor.lower()
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"Unknown Gemma 3 flavor {flavor!r}: {MODEL_FLAVORS}")
    if flavor in _RELEASED_FLAVORS:
        hf = load_hf_config(flavor, hf_assets_path)
        text: dict[str, Any] = {**_HF_DEFAULTS, **hf.get("text_config", hf)}
    else:
        text = {**_HF_DEFAULTS, **_DEBUG}
    max_context_len = text["max_position_embeddings"]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )
    return _make_config(
        text,
        attn_backend=attn_backend,
        seq_len=context_len,
        parallelism=parallelism,
    )
