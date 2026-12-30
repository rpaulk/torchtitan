# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Arcee Trinity flavors: every setting is read from the checkpoint's config.json.

``6B`` is Trinity Nano, ``26B`` Trinity Mini and ``398B`` Trinity Large. Base,
Preview and Thinking checkpoints of a size share its flavor.
"""

import dataclasses
import json
from functools import partial
from pathlib import Path
from typing import Any

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.afm.model import AFMRoPE
from torchtitan.models.cohere2_moe.model import Cohere2MoERoutedExperts
from torchtitan.models.common import (
    ColumnParallelLinear,
    Linear,
    VocabParallelEmbedding,
)
from torchtitan.models.common.activation import Sigmoid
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
    colwise_sharding_config,
    lm_head_sharding_config,
    norm_sharding_config,
    residual_activation_placement,
    token_embedding_sharding_config,
)
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.gemma4.moe import Gemma4GroupedLinear

from .model import (
    AFMoEAttention,
    AFMoEModel,
    AFMoERouterGate,
    AFMoETransformerBlock,
)

__all__ = ["MODEL_FLAVORS", "build_model_config", "make_model_config"]

MODEL_FLAVORS = ("6B", "26B", "398B")

SLIDING = "sliding_attention"
FULL = "full_attention"


def _fields(config: Any) -> dict[str, Any]:
    return {f.name: getattr(config, f.name) for f in dataclasses.fields(config) if f.init}


def _rope_theta(hf: dict[str, Any]) -> float:
    """Released files have ``rope_theta``; transformers 5 saves ``rope_parameters``."""
    rope = hf.get("rope_scaling") or hf.get("rope_parameters") or {}
    rope_type = rope.get("rope_type", rope.get("type", "default"))
    if rope_type != "default":
        raise NotImplementedError(f"AFMoE rope_type {rope_type!r}")
    return rope.get("rope_theta", hf.get("rope_theta", 10000.0))


def _check_supported(hf: dict[str, Any]) -> None:
    """Reject config.json settings this port would otherwise silently ignore."""
    if hf["model_type"] != "afmoe":
        raise ValueError(f"Not an afmoe config: {hf['model_type']!r}")
    unsupported = {
        "attention_bias": hf.get("attention_bias", False),
        "attention_dropout": hf.get("attention_dropout", 0.0),
        "hidden_act": hf.get("hidden_act", "silu") != "silu",
        "score_func": hf.get("score_func", "sigmoid") != "sigmoid",
        "route_norm": not hf.get("route_norm", True),
        "num_shared_experts": hf["num_shared_experts"] < 1,
    }
    if bad := [name for name, value in unsupported.items() if value]:
        raise NotImplementedError(f"Unsupported AFMoE config settings: {bad}")


def make_model_config(
    hf: dict[str, Any],
    attn_backend: str = "flex",
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> AFMoEModel.Config:
    """Build the model config from the contents of a HF AFMoE config.json."""
    _check_supported(hf)
    dim = hf["hidden_size"]
    n_heads = hf["num_attention_heads"]
    n_kv_heads = hf.get("num_key_value_heads") or n_heads
    head_dim = hf.get("head_dim") or dim // n_heads
    vocab_size = hf["vocab_size"]
    n_layers = hf["num_hidden_layers"]
    num_experts = hf["num_experts"]
    top_k = hf["num_experts_per_tok"]
    moe_hidden_dim = hf["moe_intermediate_size"]
    layer_types = hf.get("layer_types") or [
        SLIDING if (i + 1) % hf["global_attn_every_n_layers"] else FULL
        for i in range(n_layers)
    ]

    normal_init = partial(nn.init.normal_, std=hf["initializer_range"])
    init = {"weight": normal_init}
    enable_sp = parallelism.enable_sequence_parallel
    enable_ep = parallelism.expert_parallel_degree > 1
    layout = residual_activation_placement(enable_sp=enable_sp)

    def norm_config(size: int) -> RMSNorm.Config:
        return RMSNorm.Config(
            normalized_shape=size,
            eps=hf["rms_norm_eps"],
            param_init={"weight": nn.init.ones_},
            sharding_config=norm_sharding_config(enable_sp=enable_sp),
        )

    norm = norm_config(dim)
    full = get_attention_config(attn_backend)
    if isinstance(full, VarlenInnerAttention.Config):
        sliding = SlidingWindowVarlenInnerAttention.Config(
            sliding_window_size=hf["sliding_window"]
        )
    else:
        sliding = SlidingWindowFlexInnerAttention.Config(
            sliding_window_size=hf["sliding_window"],
            block_size=full.block_size,
            kernel_options=full.kernel_options,
        )
    rope = AFMRoPE.Config(
        dim=head_dim, max_context_length=seq_len, theta=_rope_theta(hf)
    )

    def attention(kind: str) -> AFMoEAttention.Config:
        base = make_gqa_config(
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            wqkv_param_init=init,
            wo_param_init=init,
            qk_norm=norm_config(head_dim),
            inner_attention={FULL: full, SLIDING: sliding}[kind],
            rope=rope if kind == SLIDING else None,
            enable_sp=enable_sp,
        )
        return AFMoEAttention.Config(
            **_fields(base),
            gate_proj=ColumnParallelLinear.Config(
                in_features=dim,
                out_features=n_heads * head_dim,
                param_init=init,
                sharding_config=colwise_sharding_config(input_layout=layout),
            ),
        )

    def moe() -> MoE.Config:
        experts = make_routed_experts_config(
            dim=dim,
            hidden_dim=moe_hidden_dim,
            num_experts=num_experts,
            top_k=top_k,
            param_init={name: normal_init for name in ("w1_EFD", "w2_EDF", "w3_EFD")},
            enable_ep=enable_ep,
        )
        # HF computes in the activations' dtype; the stock GroupedLinear casts to bf16.
        experts = dataclasses.replace(
            experts,
            w13=Gemma4GroupedLinear.Config(**_fields(experts.w13)),
            w2=Gemma4GroupedLinear.Config(**_fields(experts.w2)),
        )
        router = make_router_config(
            dim=dim,
            num_experts=num_experts,
            gate_param_init={"weight": nn.init.zeros_},
            score_func=Sigmoid.Config(),
            top_k=top_k,
            route_norm=True,
            route_scale=hf["route_scale"],
        )
        router = dataclasses.replace(
            router, gate=AFMoERouterGate.Config(**_fields(router.gate))
        )
        return make_moe_config(
            num_experts=num_experts,
            router=router,
            routed_experts=Cohere2MoERoutedExperts.Config(**_fields(experts)),
            shared_experts=make_shared_expert_ffn_config(
                dim=dim,
                hidden_dim=moe_hidden_dim * hf["num_shared_experts"],
                w13_param_init=init,
                w2_param_init=init,
                enable_sp=enable_sp,
            ),
            load_balance_coeff=hf["load_balance_coeff"],
            enable_sp=enable_sp,
        )

    layers = [
        AFMoETransformerBlock.Config(
            attention=attention(kind),
            attention_norm=norm,
            attention_out_norm=norm,
            ffn_norm=norm,
            ffn_out_norm=norm,
            feed_forward=make_ffn_config(
                dim=dim,
                hidden_dim=hf["intermediate_size"],
                w13_param_init=init,
                w2_param_init=init,
                enable_sp=enable_sp,
            )
            if i < hf["num_dense_layers"]
            else moe(),
        )
        for i, kind in zip(range(n_layers), layer_types, strict=True)
    ]
    return AFMoEModel.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        embed_scale=dim**0.5 if hf.get("mup_enabled") else 1.0,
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
        layers=layers,
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> AFMoEModel.Config:
    """Build ``flavor`` from ``hf_assets_path``/config.json.

    ``seq_len`` defaults to ``max_position_embeddings``.
    """
    if flavor not in MODEL_FLAVORS:
        raise KeyError(flavor)
    if hf_assets_path is None:
        raise ValueError(
            f"AFMoE {flavor} reads its settings from config.json: pass hf_assets_path"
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
