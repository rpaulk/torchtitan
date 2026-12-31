# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Apertus flavors.

Released sizes read their settings from the checkpoint's config.json.
"""

import dataclasses
import json
import math
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import spmd_types as spmd
import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import (
    ColumnParallelLinear,
    ComplexRoPE,
    Linear,
    RMSNorm,
    RowParallelLinear,
    VocabParallelEmbedding,
)
from torchtitan.models.common.config_utils import get_attention_config, make_gqa_config
from torchtitan.models.common.decoder_sharding import (
    colwise_sharding_config,
    dense_param_placement,
    feed_forward_sharding_config,
    lm_head_sharding_config,
    norm_sharding_config,
    residual_activation_placement,
    rowwise_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.param_init import depth_scaled_std
from torchtitan.models.common.rope import Llama3ScalingConfig
from .model import ApertusModel, ApertusTransformerBlock, XIELUFeedForward

__all__ = ["MODEL_FLAVORS", "build_model_config", "make_model_config"]

_NORM_INIT: dict[str, Callable] = {"weight": nn.init.ones_}
# Inverse softplus of alpha_p=0.8 and alpha_n - beta=0.3.
_XIELU_INIT: dict[str, Callable] = {
    "alpha_p": partial(nn.init.constant_, val=math.log(math.expm1(0.8))),
    "alpha_n": partial(nn.init.constant_, val=math.log(math.expm1(0.3))),
    "beta": partial(nn.init.constant_, val=0.5),
    "eps": partial(nn.init.constant_, val=-1e-6),
}


def _xielu_sharding_config(*, enable_sp: bool):
    """The FFN boundary plus placements for xIELU's own scalars (no TP)."""
    tp = spmd.R if enable_sp else spmd.I
    return dataclasses.replace(
        feed_forward_sharding_config(enable_sp=enable_sp),
        state_shardings={name: dense_param_placement(tp=tp) for name in _XIELU_INIT},
    )


def make_model_config(
    attn_backend: str = "varlen",
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
    dim: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    hidden_dim: int,
    vocab_size: int,
    theta: float = 12_000_000,
    norm_eps: float = 1e-5,
    original_seq_len: int = 8192,
    rope_factor: float = 8.0,
    low_freq_factor: float = 1.0,
    high_freq_factor: float = 4.0,
    initializer_range: float = 0.02,
    pad_token_id: int = 3,
    embedding_vocab_size: int | None = None,
    multimodal_checkpoint: bool = False,
) -> ApertusModel.Config:
    """``vocab_size`` is the width of the LM head. ``embedding_vocab_size`` is
    larger when the head is pruned to the text ids (Apertus 1.5).
    """
    linear_init: dict[str, Callable] = {
        "weight": partial(nn.init.trunc_normal_, std=initializer_range)
    }
    enable_sp = parallelism.enable_sequence_parallel
    norm_sharding = norm_sharding_config(enable_sp=enable_sp)
    x_layout = residual_activation_placement(enable_sp=enable_sp)

    def norm(size: int) -> RMSNorm.Config:
        return RMSNorm.Config(
            normalized_shape=size,
            eps=norm_eps,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding,
        )

    rope = ComplexRoPE.Config(
        dim=dim // n_heads,
        max_context_length=seq_len,
        theta=theta,
        scaling=Llama3ScalingConfig(
            factor=rope_factor,
            low_freq_factor=low_freq_factor,
            high_freq_factor=high_freq_factor,
            original_max_position_embeddings=original_seq_len,
        ),
    )
    layers = []
    for i in range(n_layers):
        depth: dict[str, Any] = {
            "weight": partial(
                nn.init.trunc_normal_, std=depth_scaled_std(initializer_range, i)
            )
        }
        layers.append(
            ApertusTransformerBlock.Config(
                attention=make_gqa_config(
                    dim=dim,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    wqkv_param_init=linear_init,
                    wo_param_init=depth,
                    inner_attention=get_attention_config(attn_backend),
                    rope=rope,
                    qk_norm=norm(dim // n_heads),
                    enable_sp=enable_sp,
                ),
                attention_norm=norm(dim),
                ffn_norm=norm(dim),
                feed_forward=XIELUFeedForward.Config(
                    w1=ColumnParallelLinear.Config(
                        in_features=dim,
                        out_features=hidden_dim,
                        param_init=linear_init,
                        sharding_config=colwise_sharding_config(input_layout=x_layout),
                    ),
                    w2=RowParallelLinear.Config(
                        in_features=hidden_dim,
                        out_features=dim,
                        param_init=depth,
                        sharding_config=rowwise_sharding_config(output_layout=x_layout),
                    ),
                    param_init=_XIELU_INIT,
                    sharding_config=_xielu_sharding_config(enable_sp=enable_sp),
                ),
            )
        )
    return ApertusModel.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        multimodal_checkpoint=multimodal_checkpoint,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=embedding_vocab_size or vocab_size,
            embedding_dim=dim,
            padding_idx=pad_token_id,
            param_init={"weight": partial(nn.init.normal_, std=initializer_range)},
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=norm(dim),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=linear_init,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
    )


# Released sizes: every setting is read from the checkpoint's config.json.
_RELEASED_FLAVORS = ("8B", "1.5-8B", "1.5-70B")
MODEL_FLAVORS = _RELEASED_FLAVORS


def load_hf_config(flavor: str, hf_assets_path: str | None) -> dict[str, Any]:
    """The checkpoint's config.json."""
    if hf_assets_path is None:
        raise ValueError(
            f"Apertus {flavor} reads its settings from config.json: pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        return json.load(f)


def _spec_from_hf(hf: dict[str, Any]) -> dict[str, Any]:
    """make_model_config arguments from a HF config.json.

    Apertus 1.5 (``apertus1p5``) nests the decoder under ``text_config``. Its
    image and audio tokenizers only produce token ids and are not ported.
    """
    multimodal = hf["model_type"] == "apertus1p5"
    if multimodal:
        hf = hf["text_config"]
    # Transformers 5 saves ``rope_parameters``; the released file has
    # ``rope_theta`` plus ``rope_scaling``.
    rope = hf.get("rope_parameters") or {
        "rope_theta": hf["rope_theta"],
        **hf["rope_scaling"],
    }
    vocab_size = hf["vocab_size"]
    return dict(
        dim=hf["hidden_size"],
        n_layers=hf["num_hidden_layers"],
        n_heads=hf["num_attention_heads"],
        n_kv_heads=hf["num_key_value_heads"],
        hidden_dim=hf["intermediate_size"],
        vocab_size=hf.get("output_vocab_size") or vocab_size,
        embedding_vocab_size=vocab_size,
        multimodal_checkpoint=multimodal,
        theta=rope["rope_theta"],
        rope_factor=rope["factor"],
        low_freq_factor=rope["low_freq_factor"],
        high_freq_factor=rope["high_freq_factor"],
        original_seq_len=rope["original_max_position_embeddings"],
        norm_eps=hf["rms_norm_eps"],
        initializer_range=hf["initializer_range"],
        pad_token_id=hf["pad_token_id"],
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "varlen",
    hf_assets_path: str | None = None,
) -> ApertusModel.Config:
    """Settings come from ``hf_assets_path``/config.json."""
    if flavor not in _RELEASED_FLAVORS:
        raise ValueError(f"Unknown Apertus flavor {flavor}: {_RELEASED_FLAVORS}")
    if parallelism.tensor_parallel_degree > 1:
        raise ValueError("Apertus has no TP sharding for xIELU yet.")
    hf = load_hf_config(flavor, hf_assets_path)
    spec = _spec_from_hf(hf)
    max_context_len = hf.get("text_config", hf)["max_position_embeddings"]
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
        **spec,
    )
