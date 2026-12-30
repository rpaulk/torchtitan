# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Dense Nemotron flavors (Luciole 1B and 23B), sized by the released config.json."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Any

import spmd_types as spmd
import torch
from torch import nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common import Linear, VocabParallelEmbedding
from torchtitan.models.common.config_utils import get_attention_config, make_gqa_config
from torchtitan.models.common.decoder_sharding import (
    dense_param_placement,
    lm_head_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.nemotron3.moe import NemotronMLP
from torchtitan.models.phi4.rope import LongRoPE
from .model import (
    check_parallelism,
    LayerNorm1P,
    NemotronModel,
    NemotronTransformerBlock,
)

__all__ = ["MODEL_FLAVORS", "build_model_config"]

_RELEASED_FLAVORS = ("1B", "23B")
MODEL_FLAVORS = ("debugmodel", *_RELEASED_FLAVORS)

# Tiny model in config.json form.
_DEBUG_CONFIG: dict[str, Any] = dict(
    model_type="nemotron",
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    vocab_size=512,
    max_position_embeddings=4096,
    norm_eps=1e-5,
    rope_theta=2000000.0,
    partial_rotary_factor=0.5,
    initializer_range=0.02,
    tie_word_embeddings=False,
)


def _replicated(*names: str) -> ShardingConfig:
    """Parameters without TP splitting; FSDP needs every one declared."""
    placement = dense_param_placement(tp=spmd.I)
    return ShardingConfig(state_shardings={name: placement for name in names})


def _init_embedding(weight: torch.Tensor, *, std: float, pad_id: int | None) -> None:
    nn.init.normal_(weight, std=std)
    if pad_id is not None:
        with torch.no_grad():
            weight[pad_id].zero_()


def _create_config(
    hf: dict[str, Any], *, attn_backend: str, seq_len: int
) -> NemotronModel.Config:
    rope_hf = hf.get("rope_parameters") or hf
    unsupported = {
        "model_type": hf.get("model_type") != "nemotron",
        "attention_bias": hf.get("attention_bias", False),
        "mlp_bias": hf.get("mlp_bias", False),
        "attention_dropout": hf.get("attention_dropout", 0.0),
        "hidden_act": hf.get("hidden_act", "relu2") != "relu2",
        "rope_type": rope_hf.get("rope_type", "default") != "default",
    }
    if bad := [name for name, value in unsupported.items() if value]:
        raise NotImplementedError(f"Unsupported Nemotron config settings: {bad}")
    dim, vocab = hf["hidden_size"], hf["vocab_size"]
    n_heads = hf["num_attention_heads"]
    head_dim = hf.get("head_dim") or dim // n_heads
    std = hf.get("initializer_range", 0.02)
    pad_id = hf.get("pad_token_id")
    init = {"weight": partial(nn.init.normal_, std=std), "bias": nn.init.zeros_}

    rotary_dim = int(head_dim * rope_hf.get("partial_rotary_factor", 1.0))
    unit = (1.0,) * (rotary_dim // 2)
    rope = LongRoPE.Config(
        dim=rotary_dim,
        max_context_length=seq_len,
        theta=rope_hf["rope_theta"],
        short_factor=unit,
        long_factor=unit,
        original_seq_len=hf["max_position_embeddings"],
    )
    # HF initializes the stored weight to one (a scale of two) and the bias to zero.
    norm = LayerNorm1P.Config(
        normalized_shape=dim,
        eps=hf["norm_eps"],
        param_init={"weight": nn.init.ones_, "bias": nn.init.zeros_},
        sharding_config=_replicated("weight", "bias"),
    )

    def linear(i: int, o: int) -> Linear.Config:
        return Linear.Config(
            in_features=i,
            out_features=o,
            param_init=init,
            sharding_config=_replicated("weight"),
        )

    layers = [
        NemotronTransformerBlock.Config(
            attention_norm=norm,
            ffn_norm=norm,
            attention=make_gqa_config(
                dim=dim,
                n_heads=n_heads,
                n_kv_heads=hf["num_key_value_heads"],
                head_dim=head_dim,
                wqkv_param_init=init,
                wo_param_init=init,
                inner_attention=get_attention_config(attn_backend),
                rope=rope,
                enable_sp=False,
            ),
            feed_forward=NemotronMLP.Config(
                up_proj=linear(dim, hf["intermediate_size"]),
                down_proj=linear(hf["intermediate_size"], dim),
            ),
        )
        for _ in range(hf["num_hidden_layers"])
    ]
    return NemotronModel.Config(
        dim=dim,
        vocab_size=vocab,
        max_context_length=seq_len,
        enable_weight_tying=hf.get("tie_word_embeddings", False),
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab,
            embedding_dim=dim,
            padding_idx=pad_id,
            param_init={"weight": partial(_init_embedding, std=std, pad_id=pad_id)},
            sharding_config=token_embedding_sharding_config(enable_sp=False),
        ),
        norm=norm,
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab,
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
    attn_backend: str = "varlen",
    hf_assets_path: str | None = None,
) -> NemotronModel.Config:
    """Released sizes read ``hf_assets_path``/config.json; the debug model is built in."""
    check_parallelism(parallelism)
    if flavor == "debugmodel":
        hf = _DEBUG_CONFIG
    elif flavor in _RELEASED_FLAVORS:
        if hf_assets_path is None:
            raise ValueError(f"Nemotron {flavor} reads config.json: pass hf_assets_path")
        with open(Path(hf_assets_path) / "config.json") as f:
            hf = json.load(f)
    else:
        raise KeyError(f"unknown Nemotron flavor {flavor!r}: {MODEL_FLAVORS}")
    max_context_len = hf["max_position_embeddings"]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )
    return _create_config(hf, attn_backend=attn_backend, seq_len=context_len)
