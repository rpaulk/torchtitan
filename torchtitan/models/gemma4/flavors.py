# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma 4 model flavors (layout follows torchtitan.models.muse_glimmer.flavors).

Per-flavor numbers come from the released HF configs (gemma-4-*/config.json).
"""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common import (
    ColumnParallelLinear,
    Linear,
    RMSNorm,
    RowParallelLinear,
    VocabParallelEmbedding,
)
from torchtitan.models.common.attention import (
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
from torchtitan.models.common.moe.token_dispatcher import LocalTokenDispatcher

from .model import (
    GLOBAL,
    GeluTanhGLU,
    Gemma4Attention,
    Gemma4GateUpLinear,
    Gemma4LMHead,
    Gemma4Model,
    Gemma4QKVLinear,
    Gemma4RMSNorm,
    Gemma4RoPE,
    Gemma4SDPAInnerAttention,
    Gemma4TransformerBlock,
    SLIDING,
)
from .moe import Gemma4GroupedLinear, Gemma4MoE, Gemma4RoutedExperts
from .ple import Gemma4LayerPLE, Gemma4PerLayerEmbedding
from .sharding import (
    moe_sharding_config,
    replicate_kv_heads,
    replicated_kv_inner_attention_sharding_config,
    unsharded_module_sharding_config,
    unsharded_state_sharding_config,
)

__all__ = ["MODEL_FLAVORS", "build_model_config", "kv_sharing_modes", "layer_types"]

_EPS = 1e-6
_NORM_INIT = {"weight": nn.init.ones_}


def _init_embedding(weight: torch.Tensor, *, std: float, pad_token_id: int) -> None:
    """As HF: std ``initializer_range`` and a zero row for the pad token."""
    nn.init.normal_(weight, std=std)
    with torch.no_grad():
        weight[pad_token_id].zero_()


def _linear(
    i: int, o: int, *, std: float, cls: type[Linear] = Linear, **kw
) -> Linear.Config:
    init = {"weight": partial(nn.init.trunc_normal_, std=std)}
    return cls.Config(in_features=i, out_features=o, param_init=init, **kw)


def _norm(
    n: int, *, sharding_config: ShardingConfig, eps: float = _EPS
) -> RMSNorm.Config:
    return Gemma4RMSNorm.Config(
        normalized_shape=n,
        eps=eps,
        param_init=_NORM_INIT,
        sharding_config=sharding_config,
    )


def _routed_experts(
    *,
    dim: int,
    hidden_dim: int,
    num_experts: int,
    top_k: int,
    enable_sp: bool,
    std: float,
) -> Gemma4RoutedExperts.Config:
    # Called inside the MoE's local region, so no boundary types.
    def grouped(i: int, o: int, **kw) -> Gemma4GroupedLinear.Config:
        return Gemma4GroupedLinear.Config(
            group_size=num_experts,
            in_features=i,
            out_features=o,
            param_init={"weight": partial(nn.init.trunc_normal_, std=std)},
            sharding_config=unsharded_state_sharding_config(
                "weight", enable_sp=enable_sp
            ),
            **kw,
        )

    return Gemma4RoutedExperts.Config(
        w13=grouped(dim, hidden_dim, num_linears=2),
        w2=grouped(hidden_dim, dim),
        activation_fn=GeluTanhGLU.Config(),
        token_dispatcher=LocalTokenDispatcher.Config(
            num_experts=num_experts, top_k=top_k
        ),
    )


def layer_types(n_layers: int, global_every: int) -> list[str]:
    """Every `global_every`-th layer (1-based) is global, as in the released configs."""
    return [GLOBAL if (i + 1) % global_every == 0 else SLIDING for i in range(n_layers)]


def kv_sharing_modes(types: list[str], num_kv_shared_layers: int) -> list[str | None]:
    """Same rule as transformers Gemma4TextConfig.kv_sharing_modes: None / 'store' / 'reuse'."""
    n = len(types)
    if num_kv_shared_layers == n:  # the MTP drafter: every K/V comes from the target
        return ["reuse"] * n
    first = n - num_kv_shared_layers
    modes: list[str | None] = [None if i < first else "reuse" for i in range(n)]
    # The last producer of each type stores its K/V even if no layer reuses it: the
    # drafter reads them from the target.
    for t in set(types):
        producer = max(i for i in range(first) if types[i] == t)
        modes[producer] = "store"
    return modes


def _inner_attention(
    kind: str,
    *,
    attn_backend: str,
    window: int,
    sharding_config: ShardingConfig,
):
    if attn_backend not in ("flex", "sdpa"):
        raise ValueError(
            f"Gemma 4 supports attn_backend 'flex' or 'sdpa', got {attn_backend!r}"
        )
    # Global layers always use SDPA, as HF does by default. Stock flex_attention
    # runs their head_dim 512 (tested without autotune on torch 2.17 dev, ROCm),
    # but autotuned flex backward gave wrong, run-to-run varying gradients on the
    # debug models' global layers.
    # TODO: report the flex autotune problem upstream with a standalone repro.
    if attn_backend == "sdpa" or kind == GLOBAL:
        return Gemma4SDPAInnerAttention.Config(
            sliding_window_size=window if kind == SLIDING else None,
            sharding_config=sharding_config,
        )
    return SlidingWindowFlexInnerAttention.Config(
        sliding_window_size=window, sharding_config=sharding_config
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
    types: list[str] | None = None,
    theta: dict[str, float] | None = None,
    partial_rotary_factor: dict[str, float] | None = None,
    eps: float = _EPS,
    initializer_range: float = 0.02,
    pad_token_id: int = 0,
    attn_backend: str,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> Gemma4Model.Config:
    for name in ("context", "pipeline", "expert"):
        if getattr(parallelism, f"{name}_parallel_degree") > 1:
            raise ValueError(f"Gemma 4 does not support {name} parallelism yet")
    tp = parallelism.tensor_parallel_degree
    if n_heads % tp != 0:
        raise ValueError(
            f"tensor parallel degree ({tp}) must divide n_heads ({n_heads})"
        )
    enable_sp = parallelism.enable_sequence_parallel
    residual = residual_activation_placement(enable_sp=enable_sp)
    norm_sharding = norm_sharding_config(enable_sp=enable_sp)
    # The input a TP-replicated K/V projection sees, gathered if sequence-parallel.
    kv_input = residual_activation_placement(enable_sp=False)
    linear = partial(_linear, std=initializer_range)
    embedding_init = {
        "weight": partial(
            _init_embedding, std=initializer_range, pad_token_id=pad_token_id
        )
    }
    types = types or layer_types(n_layers, global_every)
    theta = theta or {SLIDING: 10_000.0, GLOBAL: 1_000_000.0}
    partial_rotary_factor = partial_rotary_factor or {SLIDING: 1.0, GLOBAL: 0.25}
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
        replicate_kv = replicate_kv_heads(n_kv_heads=kv, tp=tp)

        def qkv_linear(heads: int, *, replicated: bool) -> Linear.Config:
            if replicated:
                return linear(
                    dim,
                    heads * hd,
                    sharding_config=unsharded_module_sharding_config(
                        "weight", inputs=("input",), enable_sp=False
                    ),
                )
            return linear(
                dim,
                heads * hd,
                cls=ColumnParallelLinear,
                sharding_config=colwise_sharding_config(input_layout=residual),
            )

        qkv = Gemma4QKVLinear.Config(
            head_dim=hd,
            replicate_kv=replicate_kv,
            wq=qkv_linear(n_heads, replicated=False),
            wk=None if shared else qkv_linear(kv, replicated=replicate_kv),
            wv=None if (shared or k_eq_v) else qkv_linear(kv, replicated=replicate_kv),
        )
        k_norm_sharding = (
            unsharded_state_sharding_config("weight", enable_sp=False)
            if replicate_kv
            else head_norm_sharding_config()
        )
        attention = Gemma4Attention.Config(
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=kv,
            head_dim=hd,
            qkv=qkv,
            wo=linear(
                n_heads * hd,
                dim,
                cls=RowParallelLinear,
                sharding_config=rowwise_sharding_config(output_layout=residual),
            ),
            q_norm=_norm(hd, eps=eps, sharding_config=head_norm_sharding_config()),
            k_norm=(
                None if shared else _norm(hd, eps=eps, sharding_config=k_norm_sharding)
            ),
            v_norm=(
                None
                if shared
                else Gemma4RMSNorm.Config(
                    normalized_shape=hd, eps=eps, elementwise_affine=False
                )
            ),
            rope=Gemma4RoPE.Config(
                dim=hd,
                max_context_length=seq_len,
                theta=theta[kind],
                partial_rotary_factor=partial_rotary_factor[kind],
                sharding_config=rope_cache_sharding_config(),
            ),
            inner_attention=_inner_attention(
                kind,
                attn_backend=attn_backend,
                window=sliding_window,
                sharding_config=(
                    replicated_kv_inner_attention_sharding_config()
                    if replicate_kv
                    else inner_attention_local_spmd_sharding_config()
                ),
            ),
            layer_type=kind,
            is_kv_shared_layer=shared,
            store_full_length_kv=mode == "store",
            sharding_config=gqa_attention_sharding_config(enable_sp=enable_sp),
        )
        ffn_dim = hidden_dim * (2 if double_wide_mlp and shared else 1)
        ffn = DenseFeedForward.Config(
            w13=linear(
                dim,
                ffn_dim,
                cls=Gemma4GateUpLinear,
                sharding_config=stacked_colwise_sharding_config(input_layout=residual),
            ),
            w2=linear(
                ffn_dim,
                dim,
                cls=RowParallelLinear,
                sharding_config=rowwise_sharding_config(output_layout=residual),
            ),
            activation_fn=GeluTanhGLU.Config(),
            sharding_config=feed_forward_sharding_config(enable_sp=enable_sp),
        )
        moe_kw: dict[str, Any] = {}
        if num_experts:
            moe_kw = dict(
                moe=Gemma4MoE.Config(
                    dim=dim,
                    num_experts=num_experts,
                    top_k=top_k,
                    # Called inside the MoE's local region, so no boundary types.
                    gate=linear(
                        dim,
                        num_experts,
                        sharding_config=unsharded_state_sharding_config(
                            "weight", enable_sp=enable_sp
                        ),
                    ),
                    routed_experts=_routed_experts(
                        std=initializer_range,
                        dim=dim,
                        hidden_dim=moe_hidden_dim,
                        num_experts=num_experts,
                        top_k=top_k,
                        enable_sp=enable_sp,
                    ),
                    sharding_config=moe_sharding_config(enable_sp=enable_sp),
                ),
                post_ffn_norm_1=_norm(dim, eps=eps, sharding_config=norm_sharding),
                pre_ffn_norm_2=_norm(dim, eps=eps, sharding_config=norm_sharding),
                post_ffn_norm_2=_norm(dim, eps=eps, sharding_config=norm_sharding),
            )
        ple = None
        if ple_dim:
            ple = Gemma4LayerPLE.Config(
                dim=dim,
                ple_dim=ple_dim,
                per_layer_input_gate=linear(
                    dim,
                    ple_dim,
                    sharding_config=unsharded_module_sharding_config(
                        "weight", inputs=("input",), enable_sp=enable_sp
                    ),
                ),
                per_layer_projection=linear(
                    ple_dim,
                    dim,
                    sharding_config=unsharded_module_sharding_config(
                        "weight", inputs=("input",), enable_sp=enable_sp
                    ),
                ),
                post_per_layer_input_norm=_norm(
                    dim, eps=eps, sharding_config=norm_sharding
                ),
            )
        layers.append(
            Gemma4TransformerBlock.Config(
                attention=attention,
                feed_forward=ffn,
                attention_norm=_norm(dim, eps=eps, sharding_config=norm_sharding),
                post_attention_norm=_norm(dim, eps=eps, sharding_config=norm_sharding),
                ffn_norm=_norm(dim, eps=eps, sharding_config=norm_sharding),
                post_ffn_norm=_norm(dim, eps=eps, sharding_config=norm_sharding),
                ple=ple,
                sharding_config=unsharded_state_sharding_config(
                    "layer_scalar", enable_sp=enable_sp
                ),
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
                # As HF: the pad token's row gets no gradient.
                padding_idx=pad_token_id,
                param_init=embedding_init,
                sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
            ),
            per_layer_model_projection=linear(
                dim,
                n_layers * ple_dim,
                sharding_config=unsharded_module_sharding_config(
                    "weight", inputs=("input",), enable_sp=enable_sp
                ),
            ),
            # Its input is [T, layers, ple_dim], so only the state is declared.
            per_layer_projection_norm=_norm(
                ple_dim,
                eps=eps,
                sharding_config=unsharded_state_sharding_config(
                    "weight", enable_sp=enable_sp
                ),
            ),
        )
    return Gemma4Model.Config(
        dim=dim,
        vocab_size=vocab_size,
        max_context_length=seq_len,
        enable_weight_tying=True,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            padding_idx=pad_token_id,
            param_init=embedding_init,
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=_norm(dim, eps=eps, sharding_config=norm_sharding),
        lm_head=Gemma4LMHead.Config(
            in_features=dim,
            out_features=vocab_size,
            # Tied to the token embedding, so it must not undo its init.
            param_init=embedding_init,
            softcapping=final_logit_softcapping,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
        ple=ple_model,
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
        vocab_size=2048,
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
        vocab_size=2048,
        sliding_window=8,
        global_every=3,
        num_experts=8,
        top_k=2,
        moe_hidden_dim=32,
    ),
}


# Released sizes: every setting is read from the checkpoint's config.json.
_RELEASED_FLAVORS = ("e2b", "e4b", "12b", "26b_a4b", "31b")
MODEL_FLAVORS = (*_FLAVOR_SPECS, *_RELEASED_FLAVORS)


def load_hf_config(flavor: str, hf_assets_path: str | None) -> dict[str, Any]:
    """The checkpoint's config.json."""
    if hf_assets_path is None:
        raise ValueError(
            f"Gemma 4 {flavor} reads its settings from config.json: pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        return json.load(f)


def _spec_from_hf(text: dict[str, Any]) -> dict[str, Any]:
    """_create_gemma4_config arguments from a HF ``text_config``."""
    kinds = {"full_attention": GLOBAL, "sliding_attention": SLIDING}
    rope = {kinds[k]: v for k, v in text["rope_parameters"].items()}
    moe = bool(text.get("enable_moe_block"))
    return dict(
        dim=text["hidden_size"],
        n_layers=text["num_hidden_layers"],
        n_heads=text["num_attention_heads"],
        n_kv_heads=text["num_key_value_heads"],
        hidden_dim=text["intermediate_size"],
        head_dim=text["head_dim"],
        global_head_dim=text["global_head_dim"],
        global_kv_heads=text.get("num_global_key_value_heads"),
        attention_k_eq_v=text["attention_k_eq_v"],
        vocab_size=text["vocab_size"],
        sliding_window=text["sliding_window"],
        types=[kinds[t] for t in text["layer_types"]],
        theta={k: v["rope_theta"] for k, v in rope.items()},
        partial_rotary_factor={
            k: v.get("partial_rotary_factor", 1.0) for k, v in rope.items()
        },
        eps=text["rms_norm_eps"],
        initializer_range=text["initializer_range"],
        pad_token_id=text["pad_token_id"],
        num_kv_shared_layers=text["num_kv_shared_layers"],
        double_wide_mlp=text["use_double_wide_mlp"],
        ple_dim=text["hidden_size_per_layer_input"] or None,
        num_experts=text["num_experts"] if moe else None,
        top_k=text["top_k_experts"] if moe else None,
        moe_hidden_dim=text["moe_intermediate_size"] if moe else None,
        final_logit_softcapping=text["final_logit_softcapping"],
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> Gemma4Model.Config:
    """Released sizes take their settings from ``hf_assets_path``/config.json;
    the debug models are defined here."""
    flavor = flavor.lower()
    if flavor in _RELEASED_FLAVORS:
        text = load_hf_config(flavor, hf_assets_path)["text_config"]
        spec, max_context_len = _spec_from_hf(text), text["max_position_embeddings"]
    else:
        spec, max_context_len = _FLAVOR_SPECS[flavor], 4096
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length {max_context_len} for flavor {flavor}"
        )
    return _create_gemma4_config(
        **spec,
        attn_backend=attn_backend,
        seq_len=context_len,
        parallelism=parallelism,
    )
