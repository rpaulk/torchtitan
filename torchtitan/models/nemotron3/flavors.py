# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Nemotron 3 flavors. The released sizes read every setting from the checkpoint's config.json."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import spmd_types as spmd
import torch
import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common import Linear, RMSNorm, VocabParallelEmbedding
from torchtitan.models.common.config_utils import get_attention_config, make_gqa_config
from torchtitan.models.common.decoder_sharding import (
    dense_param_placement,
    lm_head_sharding_config,
    norm_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.nn_modules import Conv1d
from torchtitan.models.common.norm import SiLUGatedGroupRMSNorm
from .config import (
    ATTENTION,
    layer_types,
    load_config,
    MAMBA,
    MLP,
    MOE,
    mtp_layer_types,
)
from .mamba import a_log_init, InnerMamba2, make_dt_bias_init, NemotronMamba2
from .model import check_parallelism, Nemotron3Model, NemotronBlock, NemotronMTP
from .moe import NemotronExperts, NemotronMLP, NemotronMoE, NemotronTopkRouter

__all__ = ["MODEL_FLAVORS", "build_model_config"]

_RELEASED_FLAVORS = (
    "4b",
    "30b_a3b",
    "3.5_lightning_30b_a3b",
    "3_super_120b_a12b",
    # OpenLLM-France's Luciole 8B: Mamba-2, attention and MLP layers.
    "luciole_8b",
    "3_ultra_550b_a55b",
)
MODEL_FLAVORS = ("debugmodel", *_RELEASED_FLAVORS)

# Tiny model with every feature, in config.json form: Mamba-2 with several groups and a chunk shorter than the
# test sequences, attention, MLP, MoE with group-limited routing and a shared expert, and the MTP head.
_DEBUG_CONFIG: dict[str, Any] = dict(
    model_type="nemotron_h",
    hidden_size=64,
    hybrid_override_pattern="ME*M-MEM*-",
    vocab_size=512,
    max_position_embeddings=4096,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    intermediate_size=96,
    mamba_num_heads=8,
    mamba_head_dim=8,
    n_groups=2,
    ssm_state_size=16,
    conv_kernel=4,
    chunk_size=8,
    n_routed_experts=8,
    num_experts_per_tok=2,
    moe_intermediate_size=32,
    moe_shared_expert_intermediate_size=48,
    n_group=2,
    topk_group=1,
    routed_scaling_factor=2.5,
    norm_topk_prob=True,
    num_nextn_predict_layers=1,
    mtp_layers_block_type=["attention", "moe"],
    layer_norm_epsilon=1e-5,
)

# Settings this implementation assumes; a config.json that says otherwise is rejected.
_FIXED = {
    "attention_bias": False,
    "mlp_bias": False,
    "use_bias": False,
    "mamba_proj_bias": False,
    "use_conv_bias": True,
    "residual_in_fp32": False,
    "n_shared_experts": 1,
    "mlp_hidden_act": "relu2",
    "mamba_hidden_act": "silu",
    "sliding_window": None,
    "tie_word_embeddings": False,
}


def _whole(*names: str) -> ShardingConfig:
    """Parameters and buffers without TP splitting; FSDP needs every one declared."""
    placement = dense_param_placement(tp=spmd.I)
    return ShardingConfig(state_shardings={name: placement for name in names})


def _create_config(
    hf: dict[str, Any], *, attn_backend: str, seq_len: int
) -> Nemotron3Model.Config:
    # Luciole's config.json names the head width ``attention_head_dim``.
    if "head_dim" not in hf and "attention_head_dim" in hf:
        hf = {**hf, "head_dim": hf["attention_head_dim"]}
    for name, value in _FIXED.items():
        if hf.get(name, value) != value:
            raise ValueError(f"Nemotron 3 does not support {name}={hf[name]!r}")
    dim, vocab, eps = hf["hidden_size"], hf["vocab_size"], hf["layer_norm_epsilon"]
    std = hf.get("initializer_range", 0.02)
    types = layer_types(hf)

    def init() -> dict[str, Callable]:
        return {"weight": partial(nn.init.normal_, std=std), "bias": nn.init.zeros_}

    def linear(i: int, o: int, param_init: dict | None = None) -> Linear.Config:
        return Linear.Config(
            in_features=i,
            out_features=o,
            param_init=param_init or init(),
            sharding_config=_whole("weight"),
        )

    def norm(size: int = dim) -> RMSNorm.Config:
        return RMSNorm.Config(
            normalized_shape=size,
            eps=eps,
            param_init={"weight": nn.init.ones_},
            sharding_config=norm_sharding_config(enable_sp=False),
        )

    def residual_out_init(t: torch.Tensor) -> None:
        # HF rescale_prenorm_residual: PyTorch's Linear default, divided by sqrt(num layers).
        nn.init.kaiming_uniform_(t, a=5**0.5)
        with torch.no_grad():
            t.div_(len(types) ** 0.5)

    def mamba() -> NemotronMamba2.Config:
        heads, head_dim = hf["mamba_num_heads"], hf["mamba_head_dim"]
        groups, state = hf["n_groups"], hf["ssm_state_size"]
        inner = heads * head_dim
        conv_dim = inner + 2 * groups * state
        kernel = hf["conv_kernel"]
        return NemotronMamba2.Config(
            n_heads=heads,
            head_dim=head_dim,
            n_groups=groups,
            state_dim=state,
            # pyrefly: ignore [bad-argument-type]
            time_step_limit=tuple(hf.get("time_step_limit", (0.0, float("inf")))),
            in_proj=linear(dim, inner + conv_dim + heads),
            conv1d=Conv1d.Config(
                in_channels=conv_dim,
                out_channels=conv_dim,
                kernel_size=kernel,
                groups=conv_dim,
                padding=kernel - 1,
                param_init=init(),
                sharding_config=_whole("weight", "bias"),
            ),
            norm=SiLUGatedGroupRMSNorm.Config(
                normalized_shape=inner,
                num_groups=groups,
                norm_before_gate=False,
                eps=eps,
                param_init={"weight": nn.init.ones_},
                sharding_config=_whole("weight"),
            ),
            out_proj=linear(inner, dim, {"weight": residual_out_init}),
            inner_attention=InnerMamba2.Config(chunk_size=hf["chunk_size"]),
            param_init={
                "A_log": a_log_init,
                "D": nn.init.ones_,
                "dt_bias": make_dt_bias_init(
                    hf.get("time_step_min", 0.001),
                    hf.get("time_step_max", 0.1),
                    hf.get("time_step_floor", 1e-4),
                ),
            },
            sharding_config=_whole("A_log", "D", "dt_bias"),
        )

    def moe() -> NemotronMoE.Config:
        experts, shared = (
            hf["n_routed_experts"],
            hf["moe_shared_expert_intermediate_size"],
        )
        # 3 Super: routed experts work in a smaller latent space around two projections.
        latent = hf.get("moe_latent_size")
        return NemotronMoE.Config(
            gate=NemotronTopkRouter.Config(
                dim=dim,
                num_experts=experts,
                top_k=hf["num_experts_per_tok"],
                n_group=hf.get("n_group", 1),
                topk_group=hf.get("topk_group", 1),
                norm_topk_prob=hf.get("norm_topk_prob", True),
                routed_scaling_factor=hf.get("routed_scaling_factor", 1.0),
                init_std=std,
                sharding_config=_whole("weight", "e_score_correction_bias"),
            ),
            fc1_latent_proj=None if latent is None else linear(dim, latent),
            fc2_latent_proj=None if latent is None else linear(latent, dim),
            experts=NemotronExperts.Config(
                dim=latent or dim,
                hidden_dim=hf["moe_intermediate_size"],
                num_experts=experts,
                init_std=std,
                sharding_config=_whole("up_proj", "down_proj"),
            ),
            shared_experts=NemotronMLP.Config(
                up_proj=linear(dim, shared), down_proj=linear(shared, dim)
            ),
        )

    def block(kind: str) -> NemotronBlock.Config:
        attention = feed_forward = None
        if kind == MAMBA:
            attention = mamba()
        elif kind == ATTENTION:
            attention = make_gqa_config(
                dim=dim,
                n_heads=hf["num_attention_heads"],
                n_kv_heads=hf["num_key_value_heads"],
                head_dim=hf["head_dim"],
                wqkv_param_init=init(),
                wo_param_init=init(),
                inner_attention=get_attention_config(attn_backend),
                rope=None,  # no positional encoding
                enable_sp=False,
            )
        elif kind == MLP:
            hidden = hf["intermediate_size"]
            feed_forward = NemotronMLP.Config(
                up_proj=linear(dim, hidden), down_proj=linear(hidden, dim)
            )
        else:
            assert kind == MOE
            feed_forward = moe()
        return NemotronBlock.Config(
            block_type=kind,
            norm=norm(),
            attention=attention,
            feed_forward=feed_forward,
        )

    mtp = None
    if depth := hf.get("num_nextn_predict_layers", 0):
        if depth != 1:
            raise ValueError(f"only one MTP step is supported, got {depth}")
        mtp = NemotronMTP.Config(
            enorm=norm(),
            hnorm=norm(),
            eh_proj=linear(2 * dim, dim),
            layers=[block(k) for k in mtp_layer_types(hf)],
            final_layernorm=norm(),
        )
    return Nemotron3Model.Config(
        dim=dim,
        vocab_size=vocab,
        max_context_length=seq_len,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab,
            embedding_dim=dim,
            param_init={"weight": partial(nn.init.normal_, std=std)},
            sharding_config=token_embedding_sharding_config(enable_sp=False),
        ),
        norm=norm(),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab,
            param_init=init(),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=[block(k) for k in types],
        mtp=mtp,
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "varlen",
    hf_assets_path: str | None = None,
) -> Nemotron3Model.Config:
    """Released sizes take their settings from ``hf_assets_path``/config.json; the debug model is defined here."""
    flavor = flavor.lower()
    check_parallelism(parallelism)
    if flavor == "debugmodel":
        hf = _DEBUG_CONFIG
    elif flavor in _RELEASED_FLAVORS:
        if hf_assets_path is None:
            raise ValueError(
                f"Nemotron 3 {flavor} reads its settings from config.json: pass hf_assets_path"
            )
        hf = load_config(hf_assets_path)
    else:
        raise KeyError(f"unknown Nemotron 3 flavor {flavor!r}: {MODEL_FLAVORS}")
    max_context_len = hf["max_position_embeddings"]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )
    return _create_config(hf, attn_backend=attn_backend, seq_len=context_len)
