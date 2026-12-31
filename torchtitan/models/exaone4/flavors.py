# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EXAONE 4 flavors: every setting is read from the checkpoint's config.json."""

import json
from collections.abc import Callable
from dataclasses import fields
from functools import partial
from pathlib import Path
from typing import Any

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import Linear, VocabParallelEmbedding
from torchtitan.models.common.attention import (
    SlidingWindowFlexInnerAttention,
    SlidingWindowVarlenInnerAttention,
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
from torchtitan.models.common.norm import InputDtypeRMSNorm
from torchtitan.models.common.rope import Llama3ScalingConfig
from .model import (
    Exaone4Model,
    Exaone4MultimodalModel,
    Exaone4RoPE,
    Exaone4TransformerBlock,
)
from .vision_config import make_vision_encoder_config

__all__ = ["MODEL_FLAVORS", "build_model_config", "make_model_config"]

# Released sizes. "4.5-33B" is the text decoder of the multimodal checkpoint and
# "4.5-33B-VL" adds its vision tower.
MODEL_FLAVORS = ("4.0-1.2B", "4.5-33B", "4.5-33B-VL")


def _rope_config(hf: dict[str, Any], *, head_dim: int, seq_len: int):
    # Released files have ``rope_scaling``; transformers 5 saves ``rope_parameters``.
    rope = hf.get("rope_parameters") or hf.get("rope_scaling") or {}
    # transformers 5 keys ``rope_parameters`` by layer type for some configs.
    rope = rope.get("full_attention", rope)
    rope_type = rope.get("rope_type", "default")
    if rope_type not in ("default", "llama3"):
        raise NotImplementedError(f"Unsupported EXAONE rope_type: {rope_type}")
    llama3 = None
    if rope_type == "llama3":
        llama3 = Llama3ScalingConfig(
            factor=rope["factor"],
            low_freq_factor=rope["low_freq_factor"],
            high_freq_factor=rope["high_freq_factor"],
            original_max_position_embeddings=rope["original_max_position_embeddings"],
        )
    return Exaone4RoPE.Config(
        dim=head_dim,
        max_context_length=seq_len,
        theta=rope.get("rope_theta", hf.get("rope_theta", 10000.0)),
        llama3=llama3,
    )


def _sliding_config(backend: str, window: int):
    cls = {
        "flex": SlidingWindowFlexInnerAttention,
        "varlen": SlidingWindowVarlenInnerAttention,
    }.get(backend)
    if cls is None:
        raise NotImplementedError(f"No sliding-window attention for {backend!r}")
    return cls.Config(sliding_window_size=window)


def make_model_config(
    hf: dict[str, Any],
    attn_backend: str = "flex",
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
    multimodal: bool = False,
) -> Exaone4Model.Config:
    """Build from the decoder's settings (``text_config`` for EXAONE 4.5)."""
    dim = hf["hidden_size"]
    n_layers = hf["num_hidden_layers"]
    n_heads = hf["num_attention_heads"]
    head_dim = hf.get("head_dim") or dim // n_heads
    vocab_size = hf["vocab_size"]
    unsupported: dict[str, Any] = {
        "hidden_act": hf.get("hidden_act", "silu") != "silu",
        "attention_dropout": hf.get("attention_dropout", 0.0),
    }
    if bad := [name for name, value in unsupported.items() if value]:
        raise NotImplementedError(f"Unsupported EXAONE config settings: {bad}")
    # HF draws every linear and embedding weight from N(0, initializer_range).
    init: dict[str, Callable] = {
        "weight": partial(nn.init.normal_, std=hf["initializer_range"])
    }
    enable_sp = parallelism.enable_sequence_parallel

    def norm(shape: int, sharding_config=None) -> InputDtypeRMSNorm.Config:
        return InputDtypeRMSNorm.Config(
            normalized_shape=shape,
            eps=hf["rms_norm_eps"],
            param_init={"weight": nn.init.ones_},
            sharding_config=sharding_config,
        )

    window = hf.get("sliding_window")
    layer_types = hf.get("layer_types")
    if layer_types is None:
        pattern = hf.get("sliding_window_pattern")
        if isinstance(pattern, str):
            pattern = len(pattern)
        layer_types = [
            # pyrefly: ignore [unsupported-operation]
            "sliding_attention" if window and (i + 1) % pattern else "full_attention"
            for i in range(n_layers)
        ]
    rope = _rope_config(hf, head_dim=head_dim, seq_len=seq_len)
    residual_norm = norm(dim, norm_sharding_config(enable_sp=enable_sp))

    def layer(layer_type: str) -> Exaone4TransformerBlock.Config:
        sliding = layer_type == "sliding_attention"
        return Exaone4TransformerBlock.Config(
            attention=make_gqa_config(
                dim=dim,
                n_heads=n_heads,
                n_kv_heads=hf["num_key_value_heads"],
                head_dim=head_dim,
                wqkv_param_init=init,
                wo_param_init=init,
                inner_attention=(
                    # pyrefly: ignore [bad-argument-type]
                    _sliding_config(attn_backend, window)
                    if sliding
                    else get_attention_config(attn_backend)
                ),
                # As HF: in a hybrid model only the sliding layers are rotated.
                rope=rope if window is None or sliding else None,
                qk_norm=norm(head_dim),
                enable_sp=enable_sp,
            ),
            attention_norm=residual_norm,
            ffn_norm=residual_norm,
            feed_forward=make_ffn_config(
                dim=dim,
                hidden_dim=hf["intermediate_size"],
                w13_param_init=init,
                w2_param_init=init,
                enable_sp=enable_sp,
            ),
        )

    return Exaone4Model.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        multimodal=multimodal,
        enable_weight_tying=hf.get("tie_word_embeddings", False),
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            padding_idx=hf.get("pad_token_id"),
            param_init=init,
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=residual_norm,
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=init,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=[layer(t) for t in layer_types[:n_layers]],
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> Exaone4Model.Config:
    """Build ``flavor`` from ``hf_assets_path``/config.json."""
    if flavor not in MODEL_FLAVORS:
        raise KeyError(flavor)
    if hf_assets_path is None:
        raise ValueError(
            f"EXAONE {flavor} reads its settings from config.json: pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        hf = json.load(f)
    multimodal = "text_config" in hf
    vision = hf.get("vision_config")
    if flavor.endswith("-VL") and vision is None:
        raise ValueError(f"{flavor} needs a checkpoint with a vision_config")
    if multimodal:
        hf = hf["text_config"]
    max_context_len = hf["max_position_embeddings"]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )
    config = make_model_config(
        hf,
        attn_backend,
        seq_len=context_len,
        parallelism=parallelism,
        multimodal=multimodal,
    )
    if not flavor.endswith("-VL"):
        return config
    return Exaone4MultimodalModel.Config(
        **{f.name: getattr(config, f.name) for f in fields(config) if f.init},
        vision_encoder=make_vision_encoder_config(vision),
    )
