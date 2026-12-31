# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""LFM2 / LFM2.5 flavors. Every setting is read from the checkpoint's config.json.

8B-A1B and 24B-A2B are ``lfm2_moe``: after ``num_dense_layers`` dense layers, the
feed-forwards are MoE.
"""

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common import (
    ComplexRoPE,
    Linear,
    RMSNorm,
    VocabParallelEmbedding,
)
from torchtitan.models.common.activation import Sigmoid
from torchtitan.models.common.config_utils import (
    get_attention_config,
    make_ffn_config,
    make_gqa_config,
)
from torchtitan.models.common.decoder_sharding import (
    dense_activation_placement,
    dense_param_placement,
    lm_head_sharding_config,
    norm_sharding_config,
    token_embedding_sharding_config,
    token_id_placement,
)
from torchtitan.models.common.hf_dtype_moe import make_hf_dtype_moe_config
from torchtitan.models.common.nn_modules import Conv1d
from torchtitan.models.common.param_init import skip_param_init
from .model import (
    CausalDepthwiseConv,
    check_parallelism,
    Lfm2Model,
    Lfm2ShortConv,
    Lfm2TransformerBlock,
)

__all__ = ["MODEL_FLAVORS", "build_model_config", "make_model_config"]

_NORM_INIT: dict[str, Callable] = {"weight": nn.init.ones_}


def _conv_layer_config(
    *, dim: int, kernel_size: int, bias: bool, initializer_range: float
) -> Lfm2ShortConv.Config:
    import spmd_types as spmd

    init: dict[str, Callable] = {
        "weight": partial(nn.init.trunc_normal_, std=initializer_range)
    }
    if bias:
        init["bias"] = nn.init.zeros_
    params = ShardingConfig(
        state_shardings={name: dense_param_placement(tp=spmd.I) for name in init}
    )
    activation = dense_activation_placement(tp=spmd.I, cp=spmd.S(0))

    def linear(out_features: int) -> Linear.Config:
        return Linear.Config(
            in_features=dim,
            out_features=out_features,
            bias=bias,
            param_init=init,
            sharding_config=params,
        )

    return Lfm2ShortConv.Config(
        in_proj=linear(3 * dim),
        conv=Conv1d.Config(
            in_channels=dim,
            out_channels=dim,
            kernel_size=kernel_size,
            padding=kernel_size - 1,
            groups=dim,
            bias=bias,
            param_init=init,
            sharding_config=params,
        ),
        out_proj=linear(dim),
        # The kernel mixes tokens along the DP-partitioned dim: a local region.
        inner_attention=CausalDepthwiseConv.Config(
            sharding_config=ShardingConfig(
                input_shardings={
                    "z_TD": activation,
                    "weight_D1K": dense_param_placement(tp=spmd.I),
                    "positions_T": token_id_placement(),
                },
                output_shardings=activation,
                local_spmd=True,
            )
        ),
    )


def make_model_config(
    attn_backend: str = "varlen",
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
    dim: int,
    layer_types: list[str],
    n_heads: int,
    n_kv_heads: int,
    hidden_dim: int,
    vocab_size: int,
    theta: float = 1_000_000,
    norm_eps: float = 1e-5,
    conv_kernel_size: int = 3,
    conv_bias: bool = False,
    initializer_range: float = 0.02,
    pad_token_id: int = 0,
    tie_word_embeddings: bool = True,
    num_dense_layers: int = 0,
    num_experts: int = 0,
    num_experts_per_tok: int = 0,
    moe_hidden_dim: int = 0,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
    use_expert_bias: bool = False,
) -> Lfm2Model.Config:
    """``num_experts > 0``: MoE feed-forwards after ``num_dense_layers`` layers."""
    check_parallelism(parallelism)
    linear_init: dict[str, Callable] = {
        "weight": partial(nn.init.trunc_normal_, std=initializer_range)
    }
    enable_sp = parallelism.enable_sequence_parallel
    norm_sharding = norm_sharding_config(enable_sp=enable_sp)

    def norm() -> RMSNorm.Config:
        return RMSNorm.Config(
            normalized_shape=dim,
            eps=norm_eps,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding,
        )

    layers = []
    for index, layer_type in enumerate(layer_types):
        if layer_type == "conv":
            attention = _conv_layer_config(
                dim=dim,
                kernel_size=conv_kernel_size,
                bias=conv_bias,
                initializer_range=initializer_range,
            )
        elif layer_type == "full_attention":
            attention = make_gqa_config(
                dim=dim,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                wqkv_param_init=linear_init,
                wo_param_init=linear_init,
                inner_attention=get_attention_config(attn_backend),
                rope=ComplexRoPE.Config(
                    dim=dim // n_heads, max_context_length=seq_len, theta=theta
                ),
                qk_norm=RMSNorm.Config(
                    normalized_shape=dim // n_heads,
                    eps=norm_eps,
                    param_init=_NORM_INIT,
                ),
                enable_sp=enable_sp,
            )
        else:
            raise ValueError(f"Unknown LFM2 layer type {layer_type!r}")
        if num_experts and index >= num_dense_layers:
            feed_forward = make_hf_dtype_moe_config(
                dim=dim,
                hidden_dim=moe_hidden_dim,
                num_experts=num_experts,
                top_k=num_experts_per_tok,
                score_func=Sigmoid.Config(),
                route_norm=norm_topk_prob,
                route_norm_epsilon=1e-6,
                route_scale=routed_scaling_factor,
                expert_bias=use_expert_bias,
                initializer_range=initializer_range,
                enable_sp=enable_sp,
            )
        else:
            feed_forward = make_ffn_config(
                dim=dim,
                hidden_dim=hidden_dim,
                w13_param_init=linear_init,
                w2_param_init=linear_init,
                enable_sp=enable_sp,
            )
        layers.append(
            Lfm2TransformerBlock.Config(
                attention=attention,
                attention_norm=norm(),
                ffn_norm=norm(),
                feed_forward=feed_forward,
            )
        )

    return Lfm2Model.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        enable_weight_tying=tie_word_embeddings,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            padding_idx=pad_token_id,
            param_init={
                "weight": skip_param_init
                if tie_word_embeddings
                else partial(nn.init.normal_, std=initializer_range)
            },
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=norm(),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=linear_init,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
    )


# Each size's base, instruct and thinking checkpoints share its shapes; so do
# LFM2 and LFM2.5 at 1.2B.
_RELEASED_FLAVORS = ("230M", "350M", "1.2B", "2.6B", "8B-A1B", "24B-A2B")
MODEL_FLAVORS = _RELEASED_FLAVORS


def load_hf_config(flavor: str, hf_assets_path: str | None) -> dict[str, Any]:
    """The checkpoint's config.json."""
    if hf_assets_path is None:
        raise ValueError(
            f"LFM2 {flavor} reads its settings from config.json: pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        return json.load(f)


def _ffn_hidden_dim(hf: dict[str, Any]) -> int:
    """As HF's ``Lfm2Config`` and ``Lfm2MLP`` compute it."""
    # ``block_ff_dim`` wins; LFM2 files have no ``intermediate_size``.
    hidden = hf["block_ff_dim"] if "block_ff_dim" in hf else hf["intermediate_size"]
    if hf.get("block_auto_adjust_ff_dim", True):
        hidden = int(2 * hidden / 3)
        multiplier = hf.get("block_ffn_dim_multiplier", 1.0)
        if multiplier is not None:
            hidden = int(multiplier * hidden)
            multiple_of = hf.get("block_multiple_of", 256)
            hidden = multiple_of * ((hidden + multiple_of - 1) // multiple_of)
    return hidden


def _spec_from_hf(hf: dict[str, Any]) -> dict[str, Any]:
    """make_model_config arguments from a HF config.json."""
    # Released files have ``rope_theta``; Transformers 5 saves ``rope_parameters``.
    rope = hf.get("rope_parameters") or {"rope_theta": hf["rope_theta"]}
    if rope.get("rope_type", "default") != "default":
        raise NotImplementedError(f"LFM2 rope_type {rope['rope_type']!r}")

    layer_types = hf.get("layer_types")
    if layer_types is None:
        n_layers = hf["num_hidden_layers"]
        full = hf.get("full_attn_idxs")
        full = range(n_layers) if full is None else full
        layer_types = [
            "full_attention" if i in full else "conv" for i in range(n_layers)
        ]
    moe: dict[str, Any] = {}
    if hf.get("model_type") == "lfm2_moe":
        # HF's Lfm2MoeMLP takes ``intermediate_size`` as it is.
        hidden_dim = hf["intermediate_size"]
        moe: dict[str, Any] = dict(
            num_dense_layers=hf["num_dense_layers"],
            num_experts=hf["num_experts"],
            num_experts_per_tok=hf["num_experts_per_tok"],
            moe_hidden_dim=hf["moe_intermediate_size"],
            norm_topk_prob=hf["norm_topk_prob"],
            routed_scaling_factor=hf.get("routed_scaling_factor", 1.0),
            use_expert_bias=hf["use_expert_bias"],
        )
    else:
        hidden_dim = _ffn_hidden_dim(hf)
    return dict(
        **moe,
        dim=hf["hidden_size"],
        layer_types=layer_types[: hf["num_hidden_layers"]],
        n_heads=hf["num_attention_heads"],
        n_kv_heads=hf["num_key_value_heads"],
        hidden_dim=hidden_dim,
        vocab_size=hf["vocab_size"],
        theta=rope["rope_theta"],
        norm_eps=hf["norm_eps"],
        conv_kernel_size=hf.get("conv_L_cache", 3),
        conv_bias=hf.get("conv_bias", False),
        initializer_range=hf["initializer_range"],
        pad_token_id=hf["pad_token_id"],
        # HF lets ``tie_embedding`` override ``tie_word_embeddings``.
        tie_word_embeddings=hf.get(
            "tie_embedding", hf.get("tie_word_embeddings", True)
        ),
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "varlen",
    hf_assets_path: str | None = None,
) -> Lfm2Model.Config:
    """Settings come from ``hf_assets_path``/config.json."""
    if flavor not in _RELEASED_FLAVORS:
        raise ValueError(f"Unknown LFM2 flavor {flavor}: {_RELEASED_FLAVORS}")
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
