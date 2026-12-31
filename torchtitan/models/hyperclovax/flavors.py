# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HyperCLOVA X flavors: every setting is read from the checkpoint's config.json."""

import json
from collections.abc import Callable
from dataclasses import fields
from functools import partial
from pathlib import Path
from typing import Any

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.afm.model import AFMRoPE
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
from torchtitan.models.exaone4.vision_config import make_vision_encoder_config
from torchtitan.models.llama3.granite import GraniteAttention, GraniteEmbedding
from .model import (
    HyperCLOVAXLMHead,
    HyperCLOVAXModel,
    HyperCLOVAXMultimodalModel,
    HyperCLOVAXTransformerBlock,
)

__all__ = ["MODEL_FLAVORS", "build_model_config", "make_model_config"]

# HyperCLOVAX-SEED-Think releases. "32B" is the text decoder of the multimodal
# checkpoint and "32B-VL" adds its vision tower.
MODEL_FLAVORS = ("14B", "32B", "32B-VL")


def make_model_config(
    hf: dict[str, Any],
    attn_backend: str = "flex",
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
    multimodal: bool = False,
) -> HyperCLOVAXModel.Config:
    """Build the model config from the contents of a HF HyperCLOVAX config.json."""
    # Transformers 5 saves ``rope_parameters``; released files have ``rope_theta``.
    rope = hf.get("rope_parameters") or {"rope_theta": hf["rope_theta"]}
    unsupported: dict[str, Any] = {
        "hidden_act": hf.get("hidden_act", "silu") != "silu",
        "attention_bias": hf.get("attention_bias", False),
        "mlp_bias": hf.get("mlp_bias", False),
        "attention_dropout": hf.get("attention_dropout", 0.0),
        "rope_scaling": hf.get("rope_scaling")
        or rope.get("rope_type", "default") != "default",
    }
    if bad := [name for name, value in unsupported.items() if value]:
        raise NotImplementedError(f"Unsupported HyperCLOVAX config settings: {bad}")

    dim = hf["hidden_size"]
    n_heads = hf["num_attention_heads"]
    head_dim = hf.get("head_dim") or dim // n_heads
    vocab_size = hf["vocab_size"]
    init: dict[str, Callable] = {
        "weight": partial(nn.init.normal_, std=hf["initializer_range"])
    }
    enable_sp = parallelism.enable_sequence_parallel
    norm = InputDtypeRMSNorm.Config(
        normalized_shape=dim,
        eps=hf["rms_norm_eps"],
        param_init={"weight": nn.init.ones_},
        sharding_config=norm_sharding_config(enable_sp=enable_sp),
    )
    gqa = make_gqa_config(
        dim=dim,
        n_heads=n_heads,
        n_kv_heads=hf["num_key_value_heads"],
        head_dim=head_dim,
        wqkv_param_init=init,
        wo_param_init=init,
        inner_attention=get_attention_config(attn_backend),
        rope=AFMRoPE.Config(
            dim=head_dim, max_context_length=seq_len, theta=rope["rope_theta"]
        ),
        enable_sp=enable_sp,
    )
    post_norm = norm if hf.get("use_post_norm", False) else None
    block = HyperCLOVAXTransformerBlock.Config(
        attention=GraniteAttention.Config(
            attention_multiplier=hf["attention_multiplier"],
            n_heads=gqa.n_heads,
            n_kv_heads=gqa.n_kv_heads,
            head_dim=gqa.head_dim,
            dim=gqa.dim,
            qkv_linear=gqa.qkv_linear,
            wo=gqa.wo,
            inner_attention=gqa.inner_attention,
            rope=gqa.rope,
            sharding_config=gqa.sharding_config,
        ),
        attention_norm=norm,
        ffn_norm=norm,
        attention_post_norm=post_norm,
        ffn_post_norm=post_norm,
        residual_multiplier=hf["residual_multiplier"],
        feed_forward=make_ffn_config(
            dim=dim,
            hidden_dim=hf["intermediate_size"],
            w13_param_init=init,
            w2_param_init=init,
            enable_sp=enable_sp,
        ),
    )
    return HyperCLOVAXModel.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        multimodal=multimodal,
        enable_weight_tying=hf.get("tie_word_embeddings", False),
        tok_embeddings=GraniteEmbedding.Config(
            multiplier=hf["embedding_multiplier"],
            num_embeddings=vocab_size,
            embedding_dim=dim,
            padding_idx=hf.get("pad_token_id"),
            param_init=init,
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=norm,
        lm_head=HyperCLOVAXLMHead.Config(
            logits_scaling=hf["logits_scaling"],
            in_features=dim,
            out_features=vocab_size,
            param_init=init,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=[block] * hf["num_hidden_layers"],
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> HyperCLOVAXModel.Config:
    """Build ``flavor`` from ``hf_assets_path``/config.json."""
    if flavor not in MODEL_FLAVORS:
        raise KeyError(flavor)
    if hf_assets_path is None:
        raise ValueError(
            f"HyperCLOVAX {flavor} reads its settings from config.json: "
            "pass hf_assets_path"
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
    # HF scales after the image features are placed, ours before: equal only at 1.
    if hf["embedding_multiplier"] != 1.0:
        raise NotImplementedError("Vision with an embedding_multiplier other than 1.")
    return HyperCLOVAXMultimodalModel.Config(
        **{f.name: getattr(config, f.name) for f in fields(config) if f.init},
        vision_encoder=make_vision_encoder_config(
            vision, projector_dim=hf["hidden_size"]
        ),
    )
