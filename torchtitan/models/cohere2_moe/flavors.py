# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Cohere2 MoE flavors.

``218B`` is CohereLabs/command-a-plus-05-2026-bf16 (Apache 2.0): 218B total,
25B active parameters. Every setting is read from the checkpoint's config.json,
whose ``text_config`` describes the text model. Vision is not ported.
"""

import dataclasses
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, Literal

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.cohere2.flavors import FULL, init_embedding, SLIDING
from torchtitan.models.cohere2.model import (
    Cohere2LayerNorm,
    Cohere2LMHead,
    Cohere2RoPE,
    Cohere2TransformerBlock,
)
from torchtitan.models.common import VocabParallelEmbedding
from torchtitan.models.common.activation import Sigmoid, Softmax
from torchtitan.models.common.attention import (
    SlidingWindowFlexInnerAttention,
    SlidingWindowVarlenInnerAttention,
    VarlenInnerAttention,
)
from torchtitan.models.common.config_utils import (
    get_attention_config,
    make_ffn_config,
    make_gqa_config,
    make_moe_config,
    make_routed_experts_config,
    make_router_config,
    make_shared_expert_ffn_config,
)
from torchtitan.models.common.decoder_sharding import (
    lm_head_sharding_config,
    norm_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.hf_dtype_moe import HFDtypeRoutedExperts
from torchtitan.models.common.nn_modules import Identity, RMSNorm
from torchtitan.models.gemma4.moe import Gemma4GroupedLinear

from .model import Cohere2MoEFeedForward, Cohere2MoEModel

__all__ = ["MODEL_FLAVORS", "build_model_config", "make_model_config"]


def make_model_config(
    attn_backend: str = "flex",
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
    dim: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    vocab_size: int,
    layer_types: list[Literal["full_attention", "sliding_attention"]],
    mlp_layer_types: list[Literal["dense", "sparse"]],
    sliding_window: int,
    theta: float,
    moe_hidden_dim: int,
    num_experts: int,
    top_k: int,
    num_shared_experts: int,
    shared_expert_combination_strategy: Literal["sum", "average"] = "average",
    expert_selection_fn: Literal["sigmoid", "softmax"] = "sigmoid",
    norm_topk_prob: bool = True,
    dense_hidden_dim: int | None = None,
    prefix_dense_sliding_window_pattern: int = 1,
    logit_scale: float = 1.0,
    norm_eps: float = 1e-5,
    rms_norm_eps: float | None = None,
    initializer_range: float = 0.02,
    pad_token_id: int = 0,
    attention_bias: bool = False,
    tie_word_embeddings: bool = True,
) -> Cohere2MoEModel.Config:
    linear_init: dict[str, Callable] = {
        "weight": partial(nn.init.trunc_normal_, std=initializer_range)
    }
    if attention_bias:
        linear_init["bias"] = nn.init.zeros_
    weight_init: dict[str, Callable] = {"weight": linear_init["weight"]}
    normal_init = partial(nn.init.normal_, std=initializer_range)
    embedding_init: dict[str, Callable] = {
        "weight": partial(
            init_embedding, std=initializer_range, pad_token_id=pad_token_id
        )
    }
    enable_sp = parallelism.enable_sequence_parallel
    enable_ep = parallelism.expert_parallel_degree > 1
    norm_cls, eps = (
        (Cohere2LayerNorm, norm_eps)
        if rms_norm_eps is None
        else (RMSNorm, rms_norm_eps)
    )
    norm = norm_cls.Config(
        normalized_shape=dim,
        eps=eps,
        param_init={"weight": nn.init.ones_},
        sharding_config=norm_sharding_config(enable_sp=enable_sp),
    )

    full = get_attention_config(attn_backend)
    if isinstance(full, VarlenInnerAttention.Config):
        sliding = SlidingWindowVarlenInnerAttention.Config(
            sliding_window_size=sliding_window
        )
    else:
        sliding = SlidingWindowFlexInnerAttention.Config(
            sliding_window_size=sliding_window,
            # pyrefly: ignore [missing-attribute]
            block_size=full.block_size,
            # pyrefly: ignore [missing-attribute]
            kernel_options=full.kernel_options,
        )
    rope = Cohere2RoPE.Config(dim=head_dim, max_context_length=seq_len, theta=theta)

    # HF: "softmax" over the top-k logits is always normalized.
    if expert_selection_fn == "sigmoid":
        score_func, route_norm = Sigmoid.Config(), norm_topk_prob
    elif expert_selection_fn == "softmax":
        score_func, route_norm = Softmax.Config(), True
    else:
        raise ValueError(f"Unknown expert_selection_fn {expert_selection_fn!r}")
    if shared_expert_combination_strategy not in ("sum", "average"):
        raise ValueError(
            "Unknown shared_expert_combination_strategy "
            f"{shared_expert_combination_strategy!r}"
        )

    def moe() -> Cohere2MoEFeedForward.Config:
        experts = make_routed_experts_config(
            dim=dim,
            hidden_dim=moe_hidden_dim,
            num_experts=num_experts,
            top_k=top_k,
            param_init={name: normal_init for name in ("w1_EFD", "w2_EDF", "w3_EFD")},
            enable_ep=enable_ep,
        )
        # HF computes in the activations' dtype; the stock GroupedLinear casts to bf16.
        w13, w2 = (
            Gemma4GroupedLinear.Config(
                **{f.name: getattr(c, f.name) for f in dataclasses.fields(c) if f.init}
            )
            for c in (experts.w13, experts.w2)
        )
        experts = dataclasses.replace(experts, w13=w13, w2=w2)
        base = make_moe_config(
            num_experts=num_experts,
            router=make_router_config(
                dim=dim,
                num_experts=num_experts,
                gate_param_init={"weight": normal_init},
                score_func=score_func,
                top_k=top_k,
                route_norm=route_norm,
            ),
            routed_experts=HFDtypeRoutedExperts.Config(
                **{
                    f.name: getattr(experts, f.name)
                    for f in dataclasses.fields(experts)
                    if f.init
                }
            ),
            shared_experts=make_shared_expert_ffn_config(
                dim=dim,
                hidden_dim=moe_hidden_dim * num_shared_experts,
                w13_param_init=weight_init,
                w2_param_init=weight_init,
                enable_sp=enable_sp,
            )
            if num_shared_experts > 0
            else None,
            enable_sp=enable_sp,
        )
        average = shared_expert_combination_strategy == "average"
        return Cohere2MoEFeedForward.Config(
            output_scale=0.5 if average and num_shared_experts > 0 else 1.0,
            **{
                f.name: getattr(base, f.name)
                for f in dataclasses.fields(base)
                if f.init
            },
        )

    layers = []
    for kind, mlp in zip(layer_types, mlp_layer_types, strict=True):
        # HF also rotates the dense prefix layers when their pattern is 1.
        rotate = kind == SLIDING or (
            mlp == "dense" and prefix_dense_sliding_window_pattern == 1
        )
        attention = make_gqa_config(
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            wqkv_param_init=linear_init,
            wo_param_init=linear_init,
            inner_attention={FULL: full, SLIDING: sliding}[kind],
            rope=rope if rotate else None,
            enable_sp=enable_sp,
        )
        if attention_bias:
            qkv = attention.qkv_linear
            attention = dataclasses.replace(
                attention,
                qkv_linear=dataclasses.replace(
                    qkv, wqkv=dataclasses.replace(qkv.wqkv, bias=True)
                ),
                wo=dataclasses.replace(attention.wo, bias=True),
            )
        if mlp == "dense":
            feed_forward = make_ffn_config(
                dim=dim,
                hidden_dim=dense_hidden_dim or moe_hidden_dim,
                w13_param_init=weight_init,
                w2_param_init=weight_init,
                enable_sp=enable_sp,
            )
        else:
            feed_forward = moe()
        layers.append(
            Cohere2TransformerBlock.Config(
                attention=attention,
                attention_norm=norm,
                ffn_norm=Identity.Config(),
                feed_forward=feed_forward,
            )
        )
    return Cohere2MoEModel.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        enable_weight_tying=tie_word_embeddings,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            padding_idx=pad_token_id,
            param_init=embedding_init,
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=norm,
        lm_head=Cohere2LMHead.Config(
            in_features=dim,
            out_features=vocab_size,
            # When tied, this also initializes the token embedding.
            param_init=embedding_init if tie_word_embeddings else weight_init,
            logit_scale=logit_scale,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
    )


# Released sizes: every setting is read from the checkpoint's config.json.
_RELEASED_FLAVORS = ("218B",)
MODEL_FLAVORS = _RELEASED_FLAVORS


def load_hf_config(flavor: str, hf_assets_path: str | None) -> dict[str, Any]:
    """The text settings of the checkpoint's config.json."""
    if hf_assets_path is None:
        raise ValueError(
            f"Cohere2 MoE {flavor} reads its settings from config.json: "
            "pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        config = json.load(f)
    return config.get("text_config", config)


def _spec_from_hf(hf: dict[str, Any]) -> dict[str, Any]:
    """make_model_config arguments from a HF text config."""
    if hf["model_type"] != "cohere2_moe":
        raise ValueError(f"Not a cohere2_moe config: {hf['model_type']!r}")
    rope = hf.get("rope_parameters") or {
        "rope_theta": hf["rope_theta"],
        **(hf.get("rope_scaling") or {}),
    }
    rope_type = rope.get("rope_type", rope.get("type", "default"))
    if rope_type != "default":
        raise NotImplementedError(f"Cohere2 MoE rope_type {rope_type!r}")
    if hf["hidden_act"] != "silu":
        raise NotImplementedError(f"Cohere2 MoE hidden_act {hf['hidden_act']!r}")
    if hf.get("attention_dropout", 0.0):
        raise NotImplementedError("Cohere2 MoE attention_dropout is not ported")

    # As Cohere2MoeConfig.__post_init__ when the lists are not saved.
    n_layers = hf["num_hidden_layers"]
    n_dense = hf.get("first_k_dense_replace", 0)
    prefix_pattern = hf.get("prefix_dense_sliding_window_pattern", 1)
    layer_types = hf.get("layer_types")
    if layer_types is None:
        pattern = hf.get("sliding_window_pattern", 4)
        layer_types = [
            SLIDING if (i + 1) % prefix_pattern else FULL for i in range(n_dense)
        ] + [SLIDING if (i + 1) % pattern else FULL for i in range(n_layers - n_dense)]
    mlp_layer_types = hf.get("mlp_layer_types") or [
        "dense" if i < n_dense else "sparse" for i in range(n_layers)
    ]
    n_heads = hf["num_attention_heads"]
    return dict(
        dim=hf["hidden_size"],
        n_heads=n_heads,
        n_kv_heads=hf.get("num_key_value_heads") or n_heads,
        head_dim=hf["head_dim"],
        vocab_size=hf["vocab_size"],
        layer_types=layer_types,
        mlp_layer_types=mlp_layer_types,
        sliding_window=hf["sliding_window"],
        theta=rope["rope_theta"],
        moe_hidden_dim=hf["intermediate_size"],
        num_experts=hf["num_experts"],
        top_k=hf["num_experts_per_tok"],
        num_shared_experts=hf["num_shared_experts"],
        shared_expert_combination_strategy=hf["shared_expert_combination_strategy"],
        expert_selection_fn=hf["expert_selection_fn"],
        norm_topk_prob=hf["norm_topk_prob"],
        dense_hidden_dim=hf.get("prefix_dense_intermediate_size"),
        prefix_dense_sliding_window_pattern=prefix_pattern,
        logit_scale=hf["logit_scale"],
        norm_eps=hf["layer_norm_eps"],
        rms_norm_eps=hf.get("rms_norm_eps"),
        initializer_range=hf["initializer_range"],
        pad_token_id=hf["pad_token_id"],
        attention_bias=hf.get("attention_bias", False),
        tie_word_embeddings=hf.get("tie_word_embeddings", True),
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> Cohere2MoEModel.Config:
    """Settings come from ``hf_assets_path``/config.json.

    ``seq_len`` defaults to ``max_position_embeddings``.
    """
    if flavor not in _RELEASED_FLAVORS:
        raise ValueError(f"Unknown Cohere2 MoE flavor {flavor}: {_RELEASED_FLAVORS}")
    hf = load_hf_config(flavor, hf_assets_path)
    return make_model_config(
        attn_backend,
        seq_len=seq_len or hf["max_position_embeddings"],
        parallelism=parallelism,
        **_spec_from_hf(hf),
    )
