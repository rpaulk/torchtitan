# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""OLMo Hybrid flavors. Every setting is read from the checkpoint's config.json."""

import dataclasses
import json
import math
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import (
    Conv1d,
    CosSinRoPE,
    Linear,
    RMSNorm,
    VocabParallelEmbedding,
)
from torchtitan.models.common.activation import SiLU
from torchtitan.models.common.attention.gdn import GDN, GDNKernel
from torchtitan.models.common.config_utils import (
    get_attention_config,
    make_ffn_config,
    make_gqa_config,
)
from torchtitan.models.common.decoder_sharding import (
    lm_head_sharding_config,
    norm_sharding_config,
    replicated_input_colwise_sharding_config,
    residual_activation_placement,
    rowwise_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.linear import RowParallelLinear
from torchtitan.models.common.norm import GatedRMSNorm
from torchtitan.models.olmo3.model import Olmo3Attention, Olmo3TransformerBlock
from torchtitan.models.qwen3_5.sharding import (
    conv_weight_sharding_config,
    gated_delta_net_sharding_config,
    gated_rms_norm_sharding_config,
    inner_gated_delta_net_sharding_config,
)

from .gdn import OlmoHybridInnerGDN
from .model import OlmoHybridLinearBlock, OlmoHybridModel

__all__ = ["MODEL_FLAVORS", "build_model_config", "make_model_config"]

# Base, Instruct SFT/DPO and Think share one architecture.
MODEL_FLAVORS = ("7B",)

_NORM_INIT: dict[str, Callable] = {"weight": nn.init.ones_}
# HF hard-codes this for the gated output norm.
_OUTPUT_NORM_EPS = 1e-5


def _init_a_log(a_log: torch.Tensor, *, low: float, high: float) -> None:
    """log of a uniform draw, as HF."""
    with torch.no_grad():
        a_log.uniform_(low, high).log_()


def _init_dt_bias(
    dt_bias: torch.Tensor, *, low: float, high: float, floor: float
) -> None:
    """Inverse softplus of a log-uniform step size, as HF."""
    with torch.no_grad():
        dt_bias.uniform_(math.log(low), math.log(high)).exp_().clamp_(min=floor)
        dt_bias.add_(torch.log(-torch.expm1(-dt_bias)))


def _linear_heads(hf: dict[str, Any]) -> tuple[int, int, int, int]:
    """Key heads, value heads, key head dim and value head dim, with HF's defaults."""
    n_keys = hf.get("linear_num_key_heads") or hf["num_attention_heads"]
    n_values = hf.get("linear_num_value_heads") or hf["num_attention_heads"]
    key_dim = hf.get("linear_key_head_dim") or int(0.75 * hf["hidden_size"] / n_keys)
    value_dim = hf.get("linear_value_head_dim") or 2 * key_dim
    return n_keys, n_values, key_dim, value_dim


def _layer_types(hf: dict[str, Any]) -> list[str]:
    n_layers = hf["num_hidden_layers"]
    types = hf.get("layer_types")
    if types is None:
        types = [
            "full_attention" if i % 4 == 3 else "linear_attention"
            for i in range(n_layers)
        ]
        if "full_attention" not in types:
            types[-1] = "full_attention"
    unknown = set(types) - {"full_attention", "linear_attention"}
    if unknown or len(types) != n_layers:
        raise ValueError(f"Invalid layer_types: {types}")
    return types


def _gdn_config(hf: dict[str, Any], *, std: float, enable_sp: bool) -> GDN.Config:
    dim = hf["hidden_size"]
    n_keys, n_values, key_dim, value_dim = _linear_heads(hf)
    kernel = hf.get("linear_conv_kernel_dim", 4)
    normal: dict[str, Any] = {"weight": partial(nn.init.normal_, std=std)}
    layout = residual_activation_placement(enable_sp=enable_sp)

    def conv(channels: int) -> Conv1d.Config:
        return Conv1d.Config(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel,
            groups=channels,
            padding=0,
            bias=False,
            param_init=normal,
            sharding_config=conv_weight_sharding_config(),
        )

    return GDN.Config(
        n_heads=n_values,
        n_key_heads=n_keys,
        key_head_dim=key_dim,
        value_head_dim=value_dim,
        conv_kernel_size=kernel,
        # HF's q, k, v, g (our z), a and b projections, rows grouped by key head.
        in_proj=Linear.Config(
            in_features=dim,
            out_features=2 * n_keys * key_dim + 2 * n_values * (value_dim + 1),
            param_init=normal,
            sharding_config=replicated_input_colwise_sharding_config(),
        ),
        conv_q=conv(n_keys * key_dim),
        conv_k=conv(n_keys * key_dim),
        conv_v=conv(n_values * value_dim),
        inner_attention=OlmoHybridInnerGDN.Config(
            conv_kernel_size=kernel,
            kernel=GDNKernel.Config(),
            beta_scale=2.0 if hf.get("linear_allow_neg_eigval", True) else 1.0,
            sharding_config=inner_gated_delta_net_sharding_config(),
        ),
        norm=GatedRMSNorm.Config(
            dim=value_dim,
            eps=_OUTPUT_NORM_EPS,
            activation_fn=SiLU.Config(),
            param_init=_NORM_INIT,
            preserve_dtype_params=("weight",),
            sharding_config=gated_rms_norm_sharding_config(),
        ),
        out_proj=RowParallelLinear.Config(
            in_features=n_values * value_dim,
            out_features=dim,
            param_init=normal,
            sharding_config=rowwise_sharding_config(output_layout=layout),
        ),
        param_init={
            "A_log": partial(
                _init_a_log,
                low=hf.get("linear_a_log_min", 0.0),
                high=hf.get("linear_a_log_max", 16.0),
            ),
            "dt_bias": partial(
                _init_dt_bias,
                low=hf.get("linear_dt_min", 0.001),
                high=hf.get("linear_dt_max", 0.1),
                floor=hf.get("linear_dt_init_floor", 1e-4),
            ),
        },
        sharding_config=gated_delta_net_sharding_config(enable_sp=enable_sp),
    )


def _rope_theta(hf: dict[str, Any]) -> float | None:
    """None means no positional encoding, as in the released checkpoints.

    Think-SFT writes ``"rope_parameters": null``. Transformers 5 fills that with
    ``rope_theta`` 10000 and rotates a model trained without RoPE, which raises
    its loss; here it stays without RoPE. To compare with HF, set
    ``"rope_parameters": {"rope_theta": null}`` in its config.json.
    """
    rope = hf.get("rope_parameters") or {}
    theta = rope.get("rope_theta")
    if theta is not None and rope.get("rope_type", "default") != "default":
        raise NotImplementedError(f"Unsupported RoPE: {rope}")
    return theta


def make_model_config(
    hf: dict[str, Any],
    attn_backend: str = "flex",
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> OlmoHybridModel.Config:
    """``hf`` is the content of an OLMo Hybrid config.json."""
    if hf.get("hidden_act", "silu") != "silu":
        raise NotImplementedError("Only SiLU is supported.")
    if hf.get("attention_dropout", 0.0):
        raise NotImplementedError("Attention dropout is not supported.")
    if hf.get("attention_bias", False):
        raise NotImplementedError("attention_bias=True is not supported.")

    dim, vocab = hf["hidden_size"], hf["vocab_size"]
    n_heads = hf["num_attention_heads"]
    n_kv_heads = hf.get("num_key_value_heads") or n_heads
    head_dim = hf.get("head_dim") or dim // n_heads
    std = hf.get("initializer_range", 0.02)
    theta = _rope_theta(hf)
    enable_sp = parallelism.enable_sequence_parallel
    normal: dict[str, Any] = {"weight": partial(nn.init.normal_, std=std)}

    def norm(size: int, *, sequence_parallel: bool = enable_sp) -> RMSNorm.Config:
        return RMSNorm.Config(
            normalized_shape=size,
            eps=hf["rms_norm_eps"],
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(enable_sp=sequence_parallel),
        )

    layers = []
    for kind in _layer_types(hf):
        feed_forward = make_ffn_config(
            dim=dim,
            hidden_dim=hf["intermediate_size"],
            w13_param_init=normal,
            w2_param_init=normal,
            enable_sp=enable_sp,
        )
        if kind == "linear_attention":
            layers.append(
                OlmoHybridLinearBlock.Config(
                    attention=_gdn_config(hf, std=std, enable_sp=enable_sp),
                    feed_forward=feed_forward,
                    attention_norm=norm(dim),
                    ffn_norm=norm(dim),
                )
            )
            continue
        gqa = make_gqa_config(
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            wqkv_param_init=normal,
            wo_param_init=normal,
            inner_attention=get_attention_config(attn_backend),
            rope=None
            if theta is None
            else CosSinRoPE.Config(
                dim=head_dim, max_context_length=seq_len, theta=theta
            ),
            enable_sp=enable_sp,
        )
        layers.append(
            Olmo3TransformerBlock.Config(
                attention=Olmo3Attention.Config(
                    **{
                        f.name: getattr(gqa, f.name)
                        for f in dataclasses.fields(gqa)
                        if f.init
                    },
                    all_heads_q_norm=norm(n_heads * head_dim, sequence_parallel=False),
                    all_heads_k_norm=norm(
                        n_kv_heads * head_dim, sequence_parallel=False
                    ),
                ),
                attention_norm=norm(dim),
                ffn_norm=norm(dim),
                feed_forward=feed_forward,
            )
        )

    return OlmoHybridModel.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab,
            embedding_dim=dim,
            padding_idx=hf.get("pad_token_id"),
            param_init=normal,
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=norm(dim),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab,
            param_init=normal,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
        enable_weight_tying=hf.get("tie_word_embeddings", False),
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> OlmoHybridModel.Config:
    """Settings come from ``hf_assets_path``/config.json."""
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"Unknown OLMo Hybrid flavor {flavor!r}: {MODEL_FLAVORS}")
    if hf_assets_path is None:
        raise ValueError(
            f"OLMo Hybrid {flavor} reads its settings from config.json: "
            "pass hf_assets_path"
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
