# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Cohere2 flavors.

Released sizes read their settings from the checkpoint's config.json.

``7B`` is CohereLabs/c4ai-command-r7b-12-2024: a gated repo, weights under
CC-BY-NC 4.0 (non-commercial use only).
"""

import dataclasses
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import VocabParallelEmbedding
from torchtitan.models.common.attention import (
    SlidingWindowFlexInnerAttention,
    SlidingWindowVarlenInnerAttention,
    VarlenInnerAttention,
)
from torchtitan.models.common.config_utils import (
    get_attention_config,
    make_ffn_config,
    make_gqa_config,
)
from torchtitan.models.common.decoder_sharding import (
    lm_head_sharding_config,
    norm_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.nn_modules import Identity

from .model import (
    Cohere2LayerNorm,
    Cohere2LMHead,
    Cohere2Model,
    Cohere2RoPE,
    Cohere2TransformerBlock,
)

__all__ = ["MODEL_FLAVORS", "build_model_config", "make_model_config"]

FULL, SLIDING = "full_attention", "sliding_attention"


def init_embedding(weight: torch.Tensor, *, std: float, pad_token_id: int) -> None:
    """As HF: std ``initializer_range`` and a zero row for the pad token."""
    nn.init.normal_(weight, std=std)
    with torch.no_grad():
        weight[pad_token_id].zero_()


def make_model_config(
    attn_backend: str = "flex",
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
    dim: int,
    n_heads: int,
    n_kv_heads: int,
    hidden_dim: int,
    vocab_size: int,
    layer_types: list[str],
    sliding_window: int,
    theta: float,
    logit_scale: float,
    norm_eps: float = 1e-5,
    initializer_range: float = 0.02,
    pad_token_id: int = 0,
    attention_bias: bool = False,
    tie_word_embeddings: bool = True,
) -> Cohere2Model.Config:
    linear_init: dict[str, Callable] = {
        "weight": partial(nn.init.trunc_normal_, std=initializer_range)
    }
    if attention_bias:
        linear_init["bias"] = nn.init.zeros_
    ffn_init: dict[str, Callable] = {"weight": linear_init["weight"]}
    embedding_init: dict[str, Callable] = {
        "weight": partial(
            init_embedding, std=initializer_range, pad_token_id=pad_token_id
        )
    }
    enable_sp = parallelism.enable_sequence_parallel
    norm = Cohere2LayerNorm.Config(
        normalized_shape=dim,
        eps=norm_eps,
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
    # As HF: ``head_dim`` is always dim // n_heads, and only sliding layers rotate.
    rope = Cohere2RoPE.Config(
        dim=dim // n_heads, max_context_length=seq_len, theta=theta
    )

    layers = []
    for kind in layer_types:
        attention = make_gqa_config(
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            wqkv_param_init=linear_init,
            wo_param_init=linear_init,
            inner_attention={FULL: full, SLIDING: sliding}[kind],
            rope=rope if kind == SLIDING else None,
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
        layers.append(
            Cohere2TransformerBlock.Config(
                attention=attention,
                attention_norm=norm,
                ffn_norm=Identity.Config(),
                feed_forward=make_ffn_config(
                    dim=dim,
                    hidden_dim=hidden_dim,
                    w13_param_init=ffn_init,
                    w2_param_init=ffn_init,
                    enable_sp=enable_sp,
                ),
            )
        )
    return Cohere2Model.Config(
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
            param_init=embedding_init if tie_word_embeddings else ffn_init,
            logit_scale=logit_scale,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
    )


# Released sizes: every setting is read from the checkpoint's config.json.
_RELEASED_FLAVORS = ("7B",)
MODEL_FLAVORS = _RELEASED_FLAVORS


def load_hf_config(flavor: str, hf_assets_path: str | None) -> dict[str, Any]:
    """The checkpoint's config.json."""
    if hf_assets_path is None:
        raise ValueError(
            f"Cohere2 {flavor} reads its settings from config.json: pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        return json.load(f)


def _spec_from_hf(hf: dict[str, Any]) -> dict[str, Any]:
    """make_model_config arguments from a HF config.json."""
    # Transformers 5 saves ``rope_parameters``; older files have ``rope_theta``
    # plus ``rope_scaling``.
    rope = hf.get("rope_parameters") or {
        "rope_theta": hf["rope_theta"],
        **(hf.get("rope_scaling") or {}),
    }
    rope_type = rope.get("rope_type", rope.get("type", "default"))
    if rope_type != "default":
        raise NotImplementedError(f"Cohere2 rope_type {rope_type!r} is not ported")
    if hf["hidden_act"] != "silu":
        raise NotImplementedError(f"Cohere2 hidden_act {hf['hidden_act']!r}")
    if hf.get("attention_dropout", 0.0):
        raise NotImplementedError("Cohere2 attention_dropout is not ported")

    types = hf.get("layer_types")
    if types is None:
        # As transformers: every ``pattern``-th layer is a full-attention layer.
        pattern = hf.get("sliding_window_pattern", 4)
        types = [
            SLIDING if (i + 1) % pattern else FULL
            for i in range(hf["num_hidden_layers"])
        ]
    n_heads = hf["num_attention_heads"]
    return dict(
        dim=hf["hidden_size"],
        n_heads=n_heads,
        n_kv_heads=hf.get("num_key_value_heads") or n_heads,
        hidden_dim=hf["intermediate_size"],
        vocab_size=hf["vocab_size"],
        layer_types=types,
        sliding_window=hf["sliding_window"],
        theta=rope["rope_theta"],
        logit_scale=hf["logit_scale"],
        norm_eps=hf["layer_norm_eps"],
        initializer_range=hf["initializer_range"],
        pad_token_id=hf["pad_token_id"],
        attention_bias=hf.get("attention_bias", False),
        # HF ignores ``use_embedding_sharing`` and defaults to tied weights.
        tie_word_embeddings=hf.get("tie_word_embeddings", True),
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> Cohere2Model.Config:
    """Settings come from ``hf_assets_path``/config.json.

    ``seq_len`` defaults to ``max_position_embeddings`` and may exceed it, as in
    HF: the released 7B file says 8192, but the model is documented for 128k.
    """
    if flavor not in _RELEASED_FLAVORS:
        raise ValueError(f"Unknown Cohere2 flavor {flavor}: {_RELEASED_FLAVORS}")
    hf = load_hf_config(flavor, hf_assets_path)
    return make_model_config(
        attn_backend,
        seq_len=seq_len or hf["max_position_embeddings"],
        parallelism=parallelism,
        **_spec_from_hf(hf),
    )
