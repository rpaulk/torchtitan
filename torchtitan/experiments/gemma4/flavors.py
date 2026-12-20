# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma 4 model flavors (layout follows torchtitan.models.muse_glimmer.flavors).

Per-flavor numbers come from the released HF configs (gemma-4-*/config.json).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import Linear, RMSNorm, VocabParallelEmbedding
from torchtitan.models.common.attention import (
    FlexInnerAttention,
    SlidingWindowFlexInnerAttention,
)
from torchtitan.models.common.feed_forward import DenseFeedForward

from .model import (
    GLOBAL,
    GeluTanhGLU,
    Gemma4Attention,
    Gemma4Model,
    Gemma4QKVLinear,
    Gemma4RoPE,
    Gemma4SDPAInnerAttention,
    Gemma4TransformerBlock,
    SLIDING,
)
from .moe import Gemma4MoE
from .ple import Gemma4LayerPLE, Gemma4PerLayerEmbedding

__all__ = ["MODEL_FLAVORS", "build_model_config", "kv_sharing_modes", "layer_types"]

_EPS = 1e-6
_LINEAR_INIT = {"weight": partial(nn.init.trunc_normal_, std=0.02)}
_NORM_INIT = {"weight": nn.init.ones_}
_EMBEDDING_INIT = {"weight": partial(nn.init.normal_, std=1.0)}


def _linear(i: int, o: int, **kw) -> Linear.Config:
    return Linear.Config(in_features=i, out_features=o, param_init=_LINEAR_INIT, **kw)


def _norm(n: int, scale: bool = True) -> RMSNorm.Config:
    if scale:
        return RMSNorm.Config(normalized_shape=n, eps=_EPS, param_init=_NORM_INIT)
    return RMSNorm.Config(normalized_shape=n, eps=_EPS, elementwise_affine=False)


def layer_types(n_layers: int, global_every: int) -> list[str]:
    """Every `global_every`-th layer (1-based) is global, as in the released configs."""
    return [GLOBAL if (i + 1) % global_every == 0 else SLIDING for i in range(n_layers)]


def kv_sharing_modes(types: list[str], num_kv_shared_layers: int) -> list[str | None]:
    """Same rule as transformers Gemma4TextConfig.kv_sharing_modes: None / 'store' / 'reuse'."""
    n = len(types)
    if num_kv_shared_layers == 0:
        return [None] * n
    first = n - num_kv_shared_layers
    modes: list[str | None] = [None if i < first else "reuse" for i in range(n)]
    for t in set(types):
        producer = max(i for i in range(first) if types[i] == t)
        modes[producer] = "store"
    return modes


def _inner_attention(kind: str, *, attn_backend: str, window: int, head_dim: int):
    # head_dim 512 (global) is beyond flash/flex kernel limits -> SDPA (HF does the same).
    if attn_backend == "sdpa" or head_dim > 256:
        return Gemma4SDPAInnerAttention.Config(
            sliding_window_size=window if kind == SLIDING else None
        )
    if attn_backend == "flex":
        if kind == SLIDING:
            return SlidingWindowFlexInnerAttention.Config(sliding_window_size=window)
        return FlexInnerAttention.Config()
    raise ValueError(
        f"Gemma 4 supports attn_backend 'flex' or 'sdpa', got {attn_backend!r}"
    )


def _create_gemma4_config(
    *,
    dim: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    hidden_dim: int,
    head_dim: int = 256,
    global_head_dim: int = 512,
    global_kv_heads: int | None = None,
    attention_k_eq_v: bool = False,
    vocab_size: int = 262144,
    sliding_window: int = 1024,
    global_every: int = 6,
    num_kv_shared_layers: int = 0,
    double_wide_mlp: bool = False,
    ple_dim: int | None = None,
    num_experts: int | None = None,
    top_k: int | None = None,
    moe_hidden_dim: int | None = None,
    final_logit_softcapping: float | None = 30.0,
    attn_backend: str,
    seq_len: int,
) -> Gemma4Model.Config:
    types = layer_types(n_layers, global_every)
    modes = kv_sharing_modes(types, num_kv_shared_layers)
    layers = []
    for i, (kind, mode) in enumerate(zip(types, modes)):
        is_global = kind == GLOBAL
        hd = global_head_dim if is_global else head_dim
        # HF Gemma4TextConfig: num_global_key_value_heads applies only with attention_k_eq_v.
        kv = (
            (global_kv_heads or n_kv_heads)
            if (is_global and attention_k_eq_v)
            else n_kv_heads
        )
        shared = mode == "reuse"
        k_eq_v = attention_k_eq_v and is_global
        qkv = Gemma4QKVLinear.Config(
            head_dim=hd,
            wq=_linear(dim, n_heads * hd),
            wk=None if shared else _linear(dim, kv * hd),
            wv=None if (shared or k_eq_v) else _linear(dim, kv * hd),
        )
        attention = Gemma4Attention.Config(
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=kv,
            head_dim=hd,
            qkv_linear=qkv,
            wo=_linear(n_heads * hd, dim),
            qk_norm=_norm(hd),
            v_norm=None if shared else _norm(hd, scale=False),
            rope=Gemma4RoPE.Config(
                dim=hd,
                max_context_length=seq_len,
                theta=1_000_000.0 if is_global else 10_000.0,
                partial_rotary_factor=0.25 if is_global else 1.0,
            ),
            inner_attention=_inner_attention(
                kind, attn_backend=attn_backend, window=sliding_window, head_dim=hd
            ),
            layer_type=kind,
            is_kv_shared_layer=shared,
            store_full_length_kv=mode == "store",
        )
        ffn_dim = hidden_dim * (2 if double_wide_mlp and shared else 1)
        ffn = DenseFeedForward.Config(
            w13=_linear(dim, ffn_dim, num_linears=2),
            w2=_linear(ffn_dim, dim),
            activation_fn=GeluTanhGLU.Config(),
        )
        moe_kw: dict[str, Any] = {}
        if num_experts:
            moe_kw = dict(
                moe=Gemma4MoE.Config(
                    dim=dim,
                    hidden_dim=moe_hidden_dim,
                    num_experts=num_experts,
                    top_k=top_k,
                    gate=_linear(dim, num_experts),
                ),
                post_ffn_norm_1=_norm(dim),
                pre_ffn_norm_2=_norm(dim),
                post_ffn_norm_2=_norm(dim),
            )
        ple = None
        if ple_dim:
            ple = Gemma4LayerPLE.Config(
                dim=dim,
                ple_dim=ple_dim,
                per_layer_input_gate=_linear(dim, ple_dim),
                per_layer_projection=_linear(ple_dim, dim),
                post_per_layer_input_norm=_norm(dim),
            )
        layers.append(
            Gemma4TransformerBlock.Config(
                attention=attention,
                feed_forward=ffn,
                attention_norm=_norm(dim),
                post_attention_norm=_norm(dim),
                ffn_norm=_norm(dim),
                post_ffn_norm=_norm(dim),
                ple=ple,
                **moe_kw,
            )
        )

    ple_model = None
    if ple_dim:
        ple_model = Gemma4PerLayerEmbedding.Config(
            vocab_size=vocab_size,
            dim=dim,
            num_layers=n_layers,
            ple_dim=ple_dim,
            tok_embeddings_per_layer=VocabParallelEmbedding.Config(
                num_embeddings=vocab_size,
                embedding_dim=n_layers * ple_dim,
                param_init=_EMBEDDING_INIT,
            ),
            per_layer_model_projection=_linear(dim, n_layers * ple_dim),
            per_layer_projection_norm=_norm(ple_dim),
        )
    return Gemma4Model.Config(
        dim=dim,
        vocab_size=vocab_size,
        max_context_length=seq_len,
        enable_weight_tying=True,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size, embedding_dim=dim, param_init=_EMBEDDING_INIT
        ),
        norm=_norm(dim),
        lm_head=_linear(dim, vocab_size),
        layers=layers,
        ple=ple_model,
        final_logit_softcapping=final_logit_softcapping,
    )


_FLAVOR_SPECS: dict[str, dict[str, Any]] = {
    # Tiny model with every Gemma 4 feature (PLE, KV sharing, double-wide MLP, k_eq_v off) for CPU tests.
    "debugmodel": dict(
        dim=64,
        n_layers=6,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=128,
        head_dim=16,
        global_head_dim=32,
        global_kv_heads=1,
        vocab_size=512,
        sliding_window=8,
        global_every=3,
        num_kv_shared_layers=2,
        double_wide_mlp=True,
        ple_dim=8,
    ),
    # Tiny MoE + k_eq_v model (26B-A4B / 12B / 31B features) for CPU tests.
    "debugmodel_moe": dict(
        dim=64,
        n_layers=6,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=96,
        head_dim=16,
        global_head_dim=32,
        global_kv_heads=1,
        attention_k_eq_v=True,
        vocab_size=512,
        sliding_window=8,
        global_every=3,
        num_experts=8,
        top_k=2,
        moe_hidden_dim=32,
    ),
    "e2b": dict(
        dim=1536,
        n_layers=35,
        n_heads=8,
        n_kv_heads=1,
        hidden_dim=6144,
        sliding_window=512,
        global_every=5,
        num_kv_shared_layers=20,
        double_wide_mlp=True,
        ple_dim=256,
    ),
    "e4b": dict(
        dim=2560,
        n_layers=42,
        n_heads=8,
        n_kv_heads=2,
        hidden_dim=10240,
        sliding_window=512,
        global_every=6,
        num_kv_shared_layers=18,
        ple_dim=256,
    ),
    "12b": dict(
        dim=3840,
        n_layers=48,
        n_heads=16,
        n_kv_heads=8,
        hidden_dim=15360,
        global_kv_heads=1,
        attention_k_eq_v=True,
    ),
    "26b_a4b": dict(
        dim=2816,
        n_layers=30,
        n_heads=16,
        n_kv_heads=8,
        hidden_dim=2112,
        global_kv_heads=2,
        attention_k_eq_v=True,
        num_experts=128,
        top_k=8,
        moe_hidden_dim=704,
    ),
    "31b": dict(
        dim=5376,
        n_layers=60,
        n_heads=32,
        n_kv_heads=16,
        hidden_dim=21504,
        global_kv_heads=4,
        attention_k_eq_v=True,
    ),
}


def _get_flavor_builder(flavor: str) -> Callable[..., Gemma4Model.Config]:
    spec = _FLAVOR_SPECS[flavor]

    def builder(
        *, attn_backend: str, seq_len: int, parallelism: ParallelismConfig | None = None
    ) -> Gemma4Model.Config:
        del parallelism  # TP/SP sharding configs: later step (CPU work is single-device)
        return _create_gemma4_config(**spec, attn_backend=attn_backend, seq_len=seq_len)

    return builder


# flavor -> (builder, max context length from the HF configs)
MODEL_FLAVORS: dict[str, tuple[Callable[..., Gemma4Model.Config], int]] = {
    "debugmodel": (_get_flavor_builder("debugmodel"), 4096),
    "debugmodel_moe": (_get_flavor_builder("debugmodel_moe"), 4096),
    "e2b": (_get_flavor_builder("e2b"), 131072),
    "e4b": (_get_flavor_builder("e4b"), 131072),
    "12b": (_get_flavor_builder("12b"), 262144),
    "26b_a4b": (_get_flavor_builder("26b_a4b"), 262144),
    "31b": (_get_flavor_builder("31b"), 262144),
}


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
) -> Gemma4Model.Config:
    """Same contract as torchtitan.models.muse_glimmer.build_model_config."""
    get_config, max_context_len = MODEL_FLAVORS[flavor.lower()]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length {max_context_len} for flavor {flavor}"
        )
    return get_config(
        attn_backend=attn_backend, seq_len=context_len, parallelism=parallelism
    )
