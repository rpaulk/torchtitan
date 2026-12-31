# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Ergo model configs, built from the checkpoint's config.json."""

import dataclasses
import json
from functools import partial
from pathlib import Path
from typing import Any

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common.activation import Sigmoid
from torchtitan.models.common.attention import (
    SlidingWindowFlexInnerAttention,
    SlidingWindowVarlenInnerAttention,
    VarlenInnerAttention,
)
from torchtitan.models.common.config_utils import (
    get_attention_config,
    make_gqa_config,
    make_moe_config,
    make_routed_experts_config,
    make_router_config,
)
from torchtitan.models.common.decoder_sharding import (
    colwise_sharding_config,
    lm_head_sharding_config,
    norm_sharding_config,
    replicated_state_sharding_config,
    residual_activation_placement,
    rowwise_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.linear import ColumnParallelLinear, RowParallelLinear
from torchtitan.models.common.moe.sharding import routed_expert_weight_placement

from .model import (
    ErgoAttention,
    ErgoDownLinear,
    ErgoEmbedding,
    ErgoLMHead,
    ErgoMLP,
    ErgoModel,
    ErgoResidualGate,
    ErgoRMSNorm,
    ErgoRoPE,
    ErgoRoutedExperts,
    ErgoRouter,
    ErgoRouterGate,
    ErgoTransformerBlock,
    Gemma4GroupedLinear,
)

__all__ = ["MODEL_FLAVORS", "build_model_config", "make_model_config"]

# The released ``model_flavor``: 55B active parameters, 1.1T in total.
MODEL_FLAVORS = ("55b",)

SLIDING = "sliding_attention"
FULL = "full_attention"


def _fields(config: Any) -> dict[str, Any]:
    return {
        f.name: getattr(config, f.name) for f in dataclasses.fields(config) if f.init
    }


def _rope_theta(hf: dict[str, Any]) -> float:
    """Released files have ``rope_theta``; transformers saves ``rope_parameters``
    per layer type, with none for full attention.
    """
    rope = hf.get("rope_parameters")
    if rope is None:
        return hf["rope_theta"]
    if SLIDING in rope or FULL in rope:
        if rope.get(FULL) is not None:
            raise NotImplementedError("Ergo full-attention layers with RoPE")
        rope = rope[SLIDING]
    if rope.get("rope_type", "default") != "default":
        raise NotImplementedError(f"Ergo rope_type {rope['rope_type']!r}")
    return rope["rope_theta"]


def _check_supported(hf: dict[str, Any]) -> None:
    """Reject config.json settings this port would otherwise silently ignore."""
    if hf["model_type"] != "ergo":
        raise ValueError(f"Not an ergo config: {hf['model_type']!r}")
    unsupported: dict[str, Any] = {
        "moe_routing_method": hf.get("moe_routing_method", "sigmoid_topk")
        != "sigmoid_topk",
        "moe_latent_size": hf.get("moe_latent_size", 0) != 0,
        "moe_expert_output_rms_norm": not hf.get("moe_expert_output_rms_norm", True),
        "tie_word_embeddings": hf.get("tie_word_embeddings", False),
        "head_dim": hf.get("head_dim")
        not in (None, hf["hidden_size"] // hf["num_attention_heads"]),
    }
    if bad := [name for name, value in unsupported.items() if value]:
        raise NotImplementedError(f"Unsupported Ergo config settings: {bad}")


def make_model_config(
    hf: dict[str, Any],
    attn_backend: str = "flex",
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> ErgoModel.Config:
    """Build the model config from the contents of a HF Ergo config.json."""
    _check_supported(hf)
    if (
        parallelism.tensor_parallel_degree > 1
        or parallelism.context_parallel_degree > 1
    ):
        raise NotImplementedError("Ergo supports FSDP and expert parallelism only")
    enable_sp = parallelism.enable_sequence_parallel
    enable_ep = parallelism.expert_parallel_degree > 1
    layout = residual_activation_placement(enable_sp=enable_sp)

    dim = hf["hidden_size"]
    n_heads = hf["num_attention_heads"]
    n_kv_heads = hf["num_key_value_heads"]
    head_dim = dim // n_heads
    vocab_size = hf["vocab_size"]
    n_layers = hf["num_hidden_layers"]
    num_experts = hf["num_experts"]
    top_k = hf["num_experts_per_tok"]
    eps = hf["rms_norm_eps"]
    window = hf.get("sliding_window") or hf["local_attention_window"]
    every = hf.get("global_attention_every_n_layers", 4)
    layer_types = hf.get("layer_types") or [
        SLIDING if (i + 1) % every else FULL for i in range(n_layers)
    ]
    mlp_types = hf.get("mlp_layer_types") or [
        "dense" if i < hf["num_dense_blocks"] else "sparse" for i in range(n_layers)
    ]

    normal = partial(nn.init.normal_, std=hf.get("initializer_range", 0.02))
    init: dict[str, Any] = {"weight": normal}

    def norm(size: int) -> ErgoRMSNorm.Config:
        return ErgoRMSNorm.Config(
            normalized_shape=size,
            eps=eps,
            param_init={"weight": nn.init.ones_},
            preserve_dtype_params=("weight",),
            sharding_config=norm_sharding_config(enable_sp=enable_sp),
        )

    gate = ErgoResidualGate.Config(
        dim=dim,
        param_init={"weight": nn.init.zeros_},
        preserve_dtype_params=("weight",),
        sharding_config=replicated_state_sharding_config("weight"),
    )

    full = get_attention_config(attn_backend)
    if isinstance(full, VarlenInnerAttention.Config):
        sliding = SlidingWindowVarlenInnerAttention.Config(sliding_window_size=window)
    else:
        sliding = SlidingWindowFlexInnerAttention.Config(
            sliding_window_size=window,
            # pyrefly: ignore [missing-attribute]
            block_size=full.block_size,
            # pyrefly: ignore [missing-attribute]
            kernel_options=full.kernel_options,
        )
    rope = ErgoRoPE.Config(
        dim=head_dim, max_context_length=seq_len, theta=_rope_theta(hf)
    )

    def attention(kind: str) -> ErgoAttention.Config:
        base = make_gqa_config(
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            wqkv_param_init=init,
            wo_param_init=init,
            qk_norm=norm(head_dim),
            inner_attention={FULL: full, SLIDING: sliding}[kind],
            rope=rope if kind == SLIDING else None,
            enable_sp=enable_sp,
        )
        return ErgoAttention.Config(
            **_fields(base),
            qk_scale=hf.get("global_attention_scale") if kind == FULL else None,
        )

    def mlp(hidden: int, *, with_norm: bool) -> ErgoMLP.Config:
        return ErgoMLP.Config(
            up_proj=ColumnParallelLinear.Config(
                in_features=dim,
                out_features=hidden,
                param_init=init,
                sharding_config=colwise_sharding_config(input_layout=layout),
            ),
            down_proj=RowParallelLinear.Config(
                in_features=hidden,
                out_features=dim,
                param_init=init,
                sharding_config=rowwise_sharding_config(output_layout=layout),
            ),
            norm=norm(dim) if with_norm else None,
        )

    def moe():
        experts = make_routed_experts_config(
            dim=dim,
            hidden_dim=hf["moe_intermediate_size"],
            num_experts=num_experts,
            top_k=top_k,
            param_init={name: normal for name in ("w1_EFD", "w2_EDF", "w3_EFD")},
            enable_ep=enable_ep,
        )
        placement = routed_expert_weight_placement(enable_ep=enable_ep)
        up = Gemma4GroupedLinear.Config(
            # pyrefly: ignore [bad-argument-type]
            **{**_fields(experts.w13), "num_linears": 1, "param_init": init}
        )
        down = ErgoDownLinear.Config(
            # pyrefly: ignore [bad-argument-type]
            **{
                **_fields(experts.w2),
                "param_init": {"weight": normal, "norm_weight": nn.init.ones_},
                "preserve_dtype_params": ("norm_weight",),
                "sharding_config": ShardingConfig(
                    state_shardings={"weight": placement, "norm_weight": placement}
                ),
            },
            eps=eps,
        )
        router = make_router_config(
            dim=dim,
            num_experts=num_experts,
            gate_param_init=init,
            score_func=Sigmoid.Config(),
            top_k=top_k,
            route_norm=True,
            route_scale=hf["moe_routed_scaling_factor"],
        )
        router = ErgoRouter.Config(
            # pyrefly: ignore [bad-argument-type]
            **{
                **_fields(router),
                "gate": ErgoRouterGate.Config(
                    # pyrefly: ignore [bad-argument-type]
                    **{**_fields(router.gate), "preserve_dtype_params": ("weight",)}
                ),
            }
        )
        config = make_moe_config(
            num_experts=num_experts,
            router=router,
            routed_experts=ErgoRoutedExperts.Config(
                # pyrefly: ignore [bad-argument-type]
                **{**_fields(experts), "w13": up, "w2": down}
            ),
            shared_experts=None,
            # A non-None coefficient is what makes MoE hold and apply the bias.
            load_balance_coeff=1e-3,
            enable_sp=enable_sp,
        )
        return dataclasses.replace(
            config,
            shared_experts=mlp(hf["shared_intermediate_size"], with_norm=True),
            freeze_expert_bias=True,
        )

    layers = [
        ErgoTransformerBlock.Config(
            attention=attention(kind),
            attention_norm=norm(dim),
            post_attention_norm=norm(dim),
            ffn_norm=norm(dim),
            post_ffn_norm=norm(dim),
            attention_gate=gate,
            ffn_gate=gate,
            # pyrefly: ignore [bad-argument-type]
            feed_forward=mlp(hf["first_dense_intermediate_size"], with_norm=False)
            if mlp_type == "dense"
            else moe(),
        )
        for kind, mlp_type in zip(layer_types, mlp_types, strict=True)
    ]
    return ErgoModel.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        tok_embeddings=ErgoEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            padding_idx=hf.get("pad_token_id"),
            param_init=init,
            preserve_dtype_params=("weight",),
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=norm(dim),
        lm_head=ErgoLMHead.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=init,
            sharding_config=lm_head_sharding_config(),
        ),
        # pyrefly: ignore [bad-argument-type]
        layers=layers,
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> ErgoModel.Config:
    """Build ``flavor`` from ``hf_assets_path``/config.json.

    ``seq_len`` defaults to ``max_position_embeddings``.
    """
    if flavor not in MODEL_FLAVORS:
        raise KeyError(flavor)
    if hf_assets_path is None:
        raise ValueError(
            "Ergo reads its settings from config.json: pass hf_assets_path"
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
