# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GPT-OSS model flavors, described by the settings of a HF ``config.json``."""

import dataclasses
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import (
    BatchWiseLoadBalanceLoss,
    ColumnParallelLinear,
    CosSinRoPE,
    HiMidLoLinear,
    Linear,
    RMSNorm,
    RoPE,
    RowParallelLinear,
    Softmax,
    TransformerBlock,
    VocabParallelEmbedding,
)
from torchtitan.models.common.activation import ClampedSwiGLU
from torchtitan.models.common.attention import (
    FlexInnerAttention,
    QKVLinear,
    SlidingWindowFlexInnerAttention,
    SlidingWindowVarlenInnerAttention,
    VarlenInnerAttention,
)
from torchtitan.models.common.config_utils import get_attention_config
from torchtitan.models.common.decoder_sharding import (
    colwise_sharding_config,
    inner_attention_local_spmd_sharding_config,
    lm_head_sharding_config,
    norm_sharding_config,
    residual_activation_placement,
    rope_cache_sharding_config,
    rowwise_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.moe import MoE, RoutedExperts, TokenChoiceTopKRouter
from torchtitan.models.common.moe.sharding import (
    moe_sharding_config,
    routed_experts_sharding_config,
    router_gate_sharding_config,
    router_sharding_config,
)
from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher
from torchtitan.models.common.param_init import depth_scaled_std
from torchtitan.models.common.rope import YaRNScalingConfig
from .model import GptOssAttention, GptOssModel, GptOssTransformerBlock
from .moe import GptOssGroupedLinear
from .sharding import attention_sharding_config, routed_expert_linear_sharding_config

__all__ = [
    "GptOssModel",
    "MODEL_FLAVORS",
    "build_model_config",
    "make_model_config",
]

_NORM_INIT = {"weight": nn.init.ones_}


def _init_embedding(weight: torch.Tensor, *, std: float, pad_id: int | None) -> None:
    """As HF: std ``initializer_range`` and a zero row for the pad token."""
    nn.init.normal_(weight, std=std)
    if pad_id is not None:
        with torch.no_grad():
            weight[pad_id].zero_()


def _output_linear_init(dim: int) -> dict[str, Callable]:
    s = dim**-0.5
    return {
        "weight": partial(nn.init.trunc_normal_, std=s, a=-3 * s, b=3 * s),
        "bias": nn.init.zeros_,
    }


def _depth_init(std: float, layer_id: int) -> dict[str, Callable]:
    return {
        "weight": partial(nn.init.trunc_normal_, std=depth_scaled_std(std, layer_id)),
        "bias": nn.init.zeros_,
    }


def _make_gptoss_attn_config(
    *,
    dim: int,
    layer_id: int,
    attn_backend: str,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    std: float,
    sliding_window_size: int | None,
    rope: RoPE.Config,
    enable_sp: bool,
) -> GptOssAttention.Config:
    """Build a fully-specified, sharded GptOssAttention.Config for a layer.

    All linear sub-configs have their in_features/out_features set.
    All linear params use depth-scaled init (including wq/wkv/wo).
    Sinks also use depth-scaled init.
    """

    inner_attention = get_attention_config(attn_backend)

    if sliding_window_size is not None and isinstance(
        inner_attention, VarlenInnerAttention.Config
    ):
        inner_attention = SlidingWindowVarlenInnerAttention.Config(
            **{
                f.name: getattr(inner_attention, f.name)
                for f in dataclasses.fields(inner_attention)
            },
            sliding_window_size=sliding_window_size,
        )
    elif sliding_window_size is not None and isinstance(
        inner_attention, FlexInnerAttention.Config
    ):
        inner_attention = SlidingWindowFlexInnerAttention.Config(
            block_size=inner_attention.block_size,
            kernel_options=inner_attention.kernel_options,
            sliding_window_size=sliding_window_size,
        )
    inner_attention = dataclasses.replace(
        inner_attention, sharding_config=inner_attention_local_spmd_sharding_config()
    )
    x_layout = residual_activation_placement(enable_sp=enable_sp)

    sinks_init = {
        "sinks": partial(nn.init.trunc_normal_, std=depth_scaled_std(std, layer_id))
    }

    qkv = QKVLinear.Config(
        head_dim=head_dim,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        wqkv=ColumnParallelLinear.Config(
            in_features=dim,
            out_features=(n_heads + 2 * n_kv_heads) * head_dim,
            bias=True,
            param_init=_depth_init(std, layer_id),
            sharding_config=colwise_sharding_config(input_layout=x_layout),
        ),
    )

    return GptOssAttention.Config(
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dim=dim,
        qkv_linear=qkv,
        wo=RowParallelLinear.Config(
            in_features=n_heads * head_dim,
            out_features=dim,
            bias=True,
            param_init=_depth_init(std, layer_id),
            sharding_config=rowwise_sharding_config(output_layout=x_layout),
        ),
        sliding_window_size=sliding_window_size,
        inner_attention=inner_attention,
        param_init=sinks_init,
        rope=dataclasses.replace(rope, sharding_config=rope_cache_sharding_config()),
        sharding_config=attention_sharding_config(enable_sp=enable_sp),
    )


def _make_gptoss_experts_config(
    *,
    dim: int,
    hidden_dim: int,
    num_experts: int,
    layer_id: int,
    top_k: int,
    std: float,
    swiglu_alpha: float,
    swiglu_limit: float,
    enable_ep: bool,
) -> RoutedExperts.Config:
    """Build a fully-specified, sharded RoutedExperts.Config for one layer."""
    # TODO: Audit GPT-OSS gate/up depth scaling separately, including its biases.
    std = depth_scaled_std(std, layer_id)
    experts_init = {
        "weight": partial(nn.init.trunc_normal_, std=std),
        "bias": partial(nn.init.trunc_normal_, std=std),
    }
    return RoutedExperts.Config(
        w13=GptOssGroupedLinear.Config(
            group_size=num_experts,
            in_features=dim,
            out_features=hidden_dim,
            num_linears=2,
            param_init=experts_init,
            sharding_config=routed_expert_linear_sharding_config(enable_ep=enable_ep),
        ),
        w2=GptOssGroupedLinear.Config(
            group_size=num_experts,
            in_features=hidden_dim,
            out_features=dim,
            param_init=experts_init,
            sharding_config=routed_expert_linear_sharding_config(enable_ep=enable_ep),
        ),
        activation_fn=ClampedSwiGLU.Config(alpha=swiglu_alpha, limit=swiglu_limit),
        token_dispatcher=AllToAllTokenDispatcher.Config(
            num_experts=num_experts,
            top_k=top_k,
        ),
        sharding_config=routed_experts_sharding_config(),
    )


def _check_supported(hf: dict[str, Any], rope: dict[str, Any]) -> None:
    """Reject config.json settings this port would otherwise silently ignore."""
    unsupported = {
        "attention_bias": not hf["attention_bias"],
        "attention_dropout": hf.get("attention_dropout", 0.0),
        "hidden_act": hf.get("hidden_act", "silu") != "silu",
        "rope_type": rope.get("rope_type") != "yarn",
        "attention_factor": rope.get("attention_factor") is not None,
        "mscale": rope.get("mscale") is not None,
        "partial_rotary_factor": rope.get("partial_rotary_factor", 1.0) != 1.0,
        "layer_types": set(hf["layer_types"]) - {"sliding_attention", "full_attention"},
        "tie_word_embeddings": hf.get("tie_word_embeddings", False),
        # HF then adds a load-balancing loss pooled over all layers.
        "output_router_logits": hf.get("output_router_logits", False),
    }
    if bad := [name for name, value in unsupported.items() if value]:
        raise ValueError(f"Unsupported GPT-OSS config settings: {bad}")


def make_model_config(
    hf: dict[str, Any],
    attn_backend: str = "varlen",
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
    load_balance_loss_coeff: float | None = None,
) -> GptOssModel.Config:
    """Build the model config from the contents of a HF ``gpt_oss`` config.json.

    Args:
        load_balance_loss_coeff: Coefficient of TorchTitan's batch-wise MoE
            load-balancing loss. ``None`` trains as HF does with the released
            ``output_router_logits: false``, without an auxiliary loss.
    """
    # transformers 5 saves ``rope_parameters``; released files have the older keys.
    rope_hf = hf.get("rope_parameters") or {
        "rope_theta": hf.get("rope_theta"),
        **(hf.get("rope_scaling") or {}),
    }
    _check_supported(hf, rope_hf)
    dim = hf["hidden_size"]
    n_heads = hf["num_attention_heads"]
    head_dim = hf.get("head_dim") or dim // n_heads
    num_experts = hf["num_local_experts"]
    top_k = hf["num_experts_per_tok"]
    std = hf["initializer_range"]
    vocab_size = hf["vocab_size"]
    pad_id = hf.get("pad_token_id")
    enable_sp = parallelism.enable_sequence_parallel
    enable_ep = parallelism.expert_parallel_degree > 1

    rope = CosSinRoPE.Config(
        dim=head_dim,
        max_context_length=seq_len,
        theta=rope_hf["rope_theta"],
        scaling=YaRNScalingConfig(
            factor=rope_hf["factor"],
            beta_fast=rope_hf.get("beta_fast") or 32.0,
            beta_slow=rope_hf.get("beta_slow") or 1.0,
            original_seq_len=rope_hf["original_max_position_embeddings"],
            truncate=rope_hf.get("truncate", True),
        ),
    )
    norm = RMSNorm.Config(
        normalized_shape=dim,
        eps=hf["rms_norm_eps"],
        param_init=_NORM_INIT,
        sharding_config=norm_sharding_config(enable_sp=enable_sp),
    )
    aux_loss = None
    if load_balance_loss_coeff is not None:
        aux_loss = BatchWiseLoadBalanceLoss.Config(
            coeff=load_balance_loss_coeff, num_experts=num_experts
        )

    layers = []
    for layer_id, layer_type in enumerate(hf["layer_types"]):
        attn_cfg = _make_gptoss_attn_config(
            dim=dim,
            layer_id=layer_id,
            attn_backend=attn_backend,
            n_heads=n_heads,
            n_kv_heads=hf["num_key_value_heads"],
            head_dim=head_dim,
            std=std,
            sliding_window_size=hf["sliding_window"]
            if layer_type == "sliding_attention"
            else None,
            rope=rope,
            enable_sp=enable_sp,
        )
        moe_cfg = MoE.Config(
            num_experts=num_experts,
            load_balance_coeff=None,
            routed_experts=_make_gptoss_experts_config(
                dim=dim,
                hidden_dim=hf["intermediate_size"],
                num_experts=num_experts,
                layer_id=layer_id,
                top_k=top_k,
                std=std,
                swiglu_alpha=hf.get("swiglu_alpha", 1.702),
                swiglu_limit=hf["swiglu_limit"],
                enable_ep=enable_ep,
            ),
            router=TokenChoiceTopKRouter.Config(
                num_experts=num_experts,
                score_func=Softmax.Config(),
                route_norm=True,
                gate=HiMidLoLinear.Config(
                    in_features=dim,
                    out_features=num_experts,
                    backward_mode="hi_mid_lo",
                    bias=True,
                    param_init=_depth_init(std, layer_id),
                    sharding_config=router_gate_sharding_config(),
                ),
                top_k=top_k,
                aux_loss=aux_loss,
                sharding_config=router_sharding_config(),
            ),
            sharding_config=moe_sharding_config(enable_sp=enable_sp),
        )
        layers.append(
            GptOssTransformerBlock.Config(
                attention=attn_cfg,
                attention_norm=norm,
                ffn_norm=norm,
                feed_forward=moe_cfg,
            )
        )
    if len(layers) != hf["num_hidden_layers"]:
        raise ValueError("layer_types does not match num_hidden_layers")

    return GptOssModel.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            padding_idx=pad_id,
            param_init={"weight": partial(_init_embedding, std=std, pad_id=pad_id)},
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=norm,
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_output_linear_init(dim),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
    )


def _released_config(
    *, num_layers: int, num_experts: int, **overrides: Any
) -> dict[str, Any]:
    """The config.json settings the released checkpoints share."""
    return {
        "attention_bias": True,
        "head_dim": 64,
        "hidden_size": 2880,
        "intermediate_size": 2880,
        "initializer_range": 0.02,
        "layer_types": [
            "sliding_attention" if i % 2 == 0 else "full_attention"
            for i in range(num_layers)
        ],
        "max_position_embeddings": 131072,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "num_experts_per_tok": 4,
        "num_hidden_layers": num_layers,
        "num_local_experts": num_experts,
        "pad_token_id": 199999,
        "rms_norm_eps": 1e-5,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 32.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "original_max_position_embeddings": 4096,
            "truncate": False,
        },
        "rope_theta": 150000,
        "sliding_window": 128,
        "swiglu_limit": 7.0,
        "vocab_size": 201088,
        **overrides,
    }


# The settings used when no assets path is given; with one, its config.json wins.
_BUILTIN_CONFIGS = {
    "debugmodel": _released_config(
        num_layers=4,
        num_experts=8,
        hidden_size=256,
        vocab_size=2048,
        pad_token_id=None,
    ),
    "20b": _released_config(num_layers=24, num_experts=32),
    "120b": _released_config(num_layers=36, num_experts=128),
    # SapienzaNLP's MinervaE: the 20B shape with its own vocabulary. Not verified
    # against HF on the released weights.
    "minervae-20b": _released_config(
        num_layers=24, num_experts=32, vocab_size=128064, pad_token_id=0
    ),
}

MODEL_FLAVORS = {
    flavor: (
        partial(make_model_config, hf, load_balance_loss_coeff=1e-3),
        hf["max_position_embeddings"],
    )
    for flavor, hf in _BUILTIN_CONFIGS.items()
}


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "varlen",
    hf_assets_path: str | None = None,
    load_balance_loss_coeff: float | None = None,
) -> GptOssModel.Config:
    """Build ``flavor``.

    With ``hf_assets_path``, the settings of a released flavor come from
    ``hf_assets_path``/config.json and training follows HF: no auxiliary loss
    unless ``load_balance_loss_coeff`` is set. Without it, the built-in released
    settings are used with TorchTitan's load-balancing loss at ``1e-3``.
    ``debugmodel`` is always built in and takes no ``hf_assets_path``.
    """
    if hf_assets_path is not None and flavor == "debugmodel":
        raise ValueError("debugmodel is built in; do not pass hf_assets_path")
    hf = _BUILTIN_CONFIGS[flavor]
    if hf_assets_path is not None:
        with open(Path(hf_assets_path) / "config.json") as f:
            hf = json.load(f)
    elif load_balance_loss_coeff is None:
        load_balance_loss_coeff = 1e-3
    max_context_len = hf["max_position_embeddings"]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )
    return make_model_config(
        hf,
        attn_backend,
        seq_len=context_len,
        parallelism=parallelism,
        load_balance_loss_coeff=load_balance_loss_coeff,
    )
