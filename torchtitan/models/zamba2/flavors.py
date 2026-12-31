# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Zamba2 flavors. Every setting is read from the checkpoint's config.json."""

import dataclasses
import json
import math
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import spmd_types as spmd
import torch
import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common import Conv1d, Linear, VocabParallelEmbedding
from torchtitan.models.common.config_utils import get_attention_config, make_gqa_config
from torchtitan.models.common.decoder_sharding import (
    dense_param_placement,
    lm_head_sharding_config,
    norm_sharding_config,
    residual_activation_placement,
    token_embedding_sharding_config,
    token_id_placement,
)
from torchtitan.models.common.norm import InputDtypeRMSNorm, SiLUGatedGroupRMSNorm
from torchtitan.models.common.param_init import skip_param_init
from torchtitan.models.common.rope import CosSinRoPE
from torchtitan.models.falcon_h1.mamba import FalconH1Mamba

from .model import (
    Zamba2Attention,
    Zamba2FeedForward,
    Zamba2HybridLayer,
    Zamba2LoRA,
    Zamba2MambaLayer,
    Zamba2Model,
    Zamba2SharedBlock,
)

__all__ = ["MODEL_FLAVORS", "build_model_config", "make_model_config"]

MODEL_FLAVORS = ("2.7B",)

_NORM_INIT: dict[str, Callable] = {"weight": nn.init.ones_}


def _init_a_log(a_log: torch.Tensor) -> None:
    """log(1 .. num_heads), as HF."""
    with torch.no_grad():
        # new_ones keeps the tensor type of ``a_log``, which may be a DTensor.
        a_log.copy_(a_log.new_ones(a_log.shape).cumsum(-1).log())


def _init_dt_bias(
    dt_bias: torch.Tensor, *, low: float, high: float, floor: float
) -> None:
    """Inverse softplus of a log-uniform time step, as HF."""
    with torch.no_grad():
        u = dt_bias.new_empty(dt_bias.shape).uniform_(math.log(low), math.log(high))
        dt = u.float().exp().clamp(min=floor)
        dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))


def _init_vocab(weight: torch.Tensor, *, std: float, pad_token_id: int) -> None:
    """For the tied embedding and lm_head: HF leaves the padding row zero."""
    nn.init.normal_(weight, std=std)
    with torch.no_grad():
        weight[pad_token_id].zero_()


def _replicated(*names: str) -> ShardingConfig:
    return ShardingConfig(
        state_shardings={name: dense_param_placement(tp=spmd.I) for name in names}
    )


def _local(*names: str, inputs: dict[str, Any]) -> ShardingConfig:
    """A module that runs on local tensors; SPMD types are checked at its boundary."""
    layout = residual_activation_placement(enable_sp=False)
    return ShardingConfig(
        state_shardings={name: dense_param_placement(tp=spmd.I) for name in names},
        input_shardings={k: layout if v is None else v for k, v in inputs.items()},
        output_shardings=layout,
        local_spmd=True,
    )


def make_model_config(
    hf: dict[str, Any],
    attn_backend: str = "flex",
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> Zamba2Model.Config:
    """``hf`` is the content of a Zamba2 config.json.

    The model rejects TP, so sequence parallelism never applies.
    """
    del parallelism
    if hf.get("hidden_act", "gelu") != "gelu":
        raise NotImplementedError("Only exact GELU is supported.")
    if hf.get("attention_dropout", 0.0):
        raise NotImplementedError("Attention dropout is not supported.")
    if hf.get("add_bias_linear", False):
        raise NotImplementedError("add_bias_linear=True is not supported.")

    if not hf.get("tie_word_embeddings", True):
        # HF's tie_word_embeddings=False also unties the shared blocks, giving
        # every hybrid layer its own copy.
        raise NotImplementedError("tie_word_embeddings=False is not supported.")

    dim, vocab = hf["hidden_size"], hf["vocab_size"]
    std, pad = hf.get("initializer_range", 0.02), hf.get("pad_token_id", 0)
    eps = hf.get("rms_norm_eps", 1e-5)
    n_heads = hf["num_attention_heads"]
    n_kv = hf.get("num_key_value_heads") or n_heads
    # The block reads the hidden state concatenated with the embeddings. As in
    # HF, a head size listed in config.json wins over the derived one.
    attn_dim = 2 * dim
    if hf.get("attention_hidden_size", attn_dim) != attn_dim:
        raise ValueError("attention_hidden_size must be 2 * hidden_size.")
    head_dim = hf.get("attention_head_dim") or attn_dim // n_heads
    hidden_dim = hf.get("intermediate_size") or 4 * dim
    rank = hf.get("adapter_rank", 128)

    block_types = hf.get("layers_block_type") or hf.get("layer_types")
    if block_types is None:
        raise ValueError("config.json must list layers_block_type.")
    unknown = set(block_types) - {"mamba", "linear_attention", "hybrid"}
    if unknown:
        raise ValueError(f"Unknown layer types: {unknown}")
    hybrid_ids = [i for i, t in enumerate(block_types) if t == "hybrid"]
    if hf.get("hybrid_layer_ids", hybrid_ids) != hybrid_ids:
        raise ValueError("hybrid_layer_ids disagrees with layers_block_type.")
    num_hybrid = len(hybrid_ids)
    num_blocks = min(hf.get("num_mem_blocks", 1), num_hybrid)

    inner = int(hf.get("mamba_expand", 2) * dim)
    heads, groups = hf["n_mamba_heads"], hf.get("mamba_ngroups", 1)
    state, kernel = hf.get("mamba_d_state", 64), hf.get("mamba_d_conv", 4)
    if (
        hf.get("mamba_headdim", inner // heads) * heads != inner
        or heads % groups
        or inner % groups
    ):
        raise ValueError("Inconsistent Mamba head, group and state sizes.")
    conv_dim = inner + 2 * groups * state

    normal: dict[str, Any] = {"weight": partial(nn.init.normal_, std=std)}
    norm_sharding = norm_sharding_config(enable_sp=False)
    x_layout = residual_activation_placement(enable_sp=False)

    def linear(i: int, o: int) -> Linear.Config:
        return Linear.Config(
            in_features=i,
            out_features=o,
            param_init=normal,
            sharding_config=_replicated("weight"),
        )

    def lora(i: int, o: int) -> Zamba2LoRA.Config:
        return Zamba2LoRA.Config(down=linear(i, rank), up=linear(rank, o))

    def norm(size: int) -> InputDtypeRMSNorm.Config:
        return InputDtypeRMSNorm.Config(
            cast_output=False,
            normalized_shape=size,
            eps=eps,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding,
        )

    rope = None
    if hf.get("use_mem_rope", False):
        params = hf.get("rope_parameters") or hf.get("rope_scaling") or {}
        if params.get("rope_type", "default") != "default" or hf.get(
            "use_long_context", False
        ):
            raise NotImplementedError("Only the default RoPE is supported.")
        rope = CosSinRoPE.Config(
            dim=head_dim,
            max_context_length=seq_len,
            # pyrefly: ignore [bad-argument-type]
            theta=params.get("rope_theta", hf.get("rope_theta", 10000.0)),
        )

    def shared_block(block_id: int) -> Zamba2SharedBlock.Config:
        indices = tuple(range(block_id, num_hybrid, num_blocks))
        gqa = make_gqa_config(
            dim=attn_dim,
            n_heads=n_heads,
            n_kv_heads=n_kv,
            head_dim=head_dim,
            wqkv_param_init=normal,
            wo_param_init=normal,
            inner_attention=get_attention_config(attn_backend),
            rope=rope,
            enable_sp=False,
        )
        fields: dict[str, Any] = {
            f.name: getattr(gqa, f.name)
            for f in dataclasses.fields(gqa)
            if not f.name.startswith("_")
        }
        # The block reads 2 * dim features and writes dim.
        fields["wo"] = dataclasses.replace(gqa.wo, out_features=dim)
        if hf.get("use_shared_attention_adapter", False):
            # HF adds an attn_dim-wide adapter output to each of Q, K and V.
            if not n_kv * head_dim == n_heads * head_dim == attn_dim:
                raise ValueError("Attention adapters need attn_dim-wide Q, K, V.")
            fields["adapter_indices"] = indices
            fields["q_adapter"] = lora(attn_dim, attn_dim)
            fields["k_adapter"] = lora(attn_dim, attn_dim)
            fields["v_adapter"] = lora(attn_dim, attn_dim)
        attention = Zamba2Attention.Config(
            softmax_scaling=(head_dim / 2) ** -0.5, **fields
        )
        feed_forward = Zamba2FeedForward.Config(
            gate_up=linear(dim, 2 * hidden_dim),
            w2=linear(hidden_dim, dim),
            adapter_indices=indices,
            adapter=lora(dim, 2 * hidden_dim),
            sharding_config=_local(inputs={"x": None}),
        )
        return Zamba2SharedBlock.Config(
            attention=attention,
            feed_forward=feed_forward,
            attention_norm=norm(attn_dim),
            ffn_norm=norm(dim),
        )

    # HF's conv always has a bias: it ignores use_conv_bias.
    conv_init = dict(normal) | {"bias": nn.init.zeros_}
    t_min = hf.get("time_step_min", 0.001)

    def mamba() -> FalconH1Mamba.Config:
        return FalconH1Mamba.Config(
            inner_dim=inner,
            num_heads=heads,
            head_dim=inner // heads,
            state_size=state,
            n_groups=groups,
            conv_kernel=kernel,
            chunk_size=hf.get("chunk_size", 256),
            in_multiplier=1.0,
            section_multipliers=(1.0,) * 5,
            # HF clamps to (time_step_min, inf), not to config's time_step_limit.
            time_step_limit=(float(t_min), math.inf),
            in_proj=linear(dim, inner + conv_dim + heads),
            conv1d=Conv1d.Config(
                in_channels=conv_dim,
                out_channels=conv_dim,
                kernel_size=kernel,
                padding=kernel - 1,
                groups=conv_dim,
                bias=True,
                param_init=conv_init,
                sharding_config=_replicated(*conv_init),
            ),
            norm=SiLUGatedGroupRMSNorm.Config(
                normalized_shape=inner,
                # Hardcoded in HF's mixer, independent of rms_norm_eps.
                eps=1e-5,
                num_groups=groups,
                norm_before_gate=False,
                param_init=_NORM_INIT,
                sharding_config=_replicated("weight"),
            ),
            out_proj=linear(inner, dim),
            param_init={
                "dt_bias": partial(
                    _init_dt_bias,
                    low=t_min,
                    high=hf.get("time_step_max", 0.1),
                    floor=hf.get("time_step_floor", 1e-4),
                ),
                "A_log": _init_a_log,
                "D": nn.init.ones_,
            },
            sharding_config=_local(
                "dt_bias",
                "A_log",
                "D",
                inputs={"x_TD": x_layout, "positions_T": token_id_placement()},
            ),
        )

    layers = []
    hybrid_idx = 0
    for block_type in block_types:
        if block_type != "hybrid":
            # pyrefly: ignore [bad-argument-type]
            layers.append(Zamba2MambaLayer.Config(mamba_norm=norm(dim), mamba=mamba()))
            continue
        layers.append(
            # pyrefly: ignore [bad-argument-type]
            Zamba2HybridLayer.Config(
                mamba_norm=norm(dim),
                mamba=mamba(),
                block_id=hybrid_idx % num_blocks,
                hybrid_idx=hybrid_idx,
                linear=dataclasses.replace(
                    linear(dim, dim),
                    sharding_config=_local("weight", inputs={"input": None}),
                ),
            )
        )
        hybrid_idx += 1

    vocab_init: dict[str, Callable] = {
        "weight": partial(_init_vocab, std=std, pad_token_id=pad)
    }
    return Zamba2Model.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab,
        enable_weight_tying=True,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab,
            embedding_dim=dim,
            padding_idx=pad,
            param_init={"weight": skip_param_init},
            sharding_config=token_embedding_sharding_config(enable_sp=False),
        ),
        norm=norm(dim),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab,
            param_init=vocab_init,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
        shared_blocks=[shared_block(i) for i in range(num_blocks)],
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> Zamba2Model.Config:
    """Settings come from ``hf_assets_path``/config.json."""
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"Unknown Zamba2 flavor {flavor!r}; known: {MODEL_FLAVORS}")
    if hf_assets_path is None:
        raise ValueError(
            f"Zamba2 {flavor} reads its settings from config.json: pass hf_assets_path"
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
