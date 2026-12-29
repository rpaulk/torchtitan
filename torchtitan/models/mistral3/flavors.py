# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mistral 3 flavors. Every model setting is read from the checkpoint's config.json."""

import json
import math
from functools import partial
from pathlib import Path
from typing import Any

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import (
    ComplexRoPE,
    Linear,
    RMSNorm,
    VocabParallelEmbedding,
)
from torchtitan.models.common.decoder_sharding import (
    lm_head_sharding_config,
    norm_sharding_config,
    rope_cache_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.llama3.flavors import _build_llama3_layers

from .model import Mistral3Model

__all__ = ["MODEL_FLAVORS", "build_model_config"]

_NORM_INIT = {"weight": nn.init.ones_}

MODEL_FLAVORS = ("24B", "medium3_5_128B")


def _load_text_config(flavor: str, hf_assets_path: str | None) -> dict[str, Any]:
    """The text model's settings in the checkpoint's config.json."""
    if hf_assets_path is None:
        raise ValueError(
            f"Mistral 3 {flavor} reads its settings from config.json: "
            "pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        config = json.load(f)
    # Text-only (model_type "mistral") checkpoints have no text_config.
    text = config.get("text_config", config)
    rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
    rope_type = rope.get("rope_type", "default")
    unsupported = {
        "rope_type": rope_type not in ("default", "yarn"),
        "llama_4_scaling_beta": bool(rope.get("llama_4_scaling_beta")),
        "attention_dropout": bool(text.get("attention_dropout")),
        "sliding_window": text.get("sliding_window") is not None,
        "hidden_act": text["hidden_act"] != "silu",
        "tie_word_embeddings": config.get("tie_word_embeddings", False)
        or text.get("tie_word_embeddings", False),
    }
    if bad := [name for name, is_bad in unsupported.items() if is_bad]:
        raise ValueError(f"Mistral 3 does not support these config.json values: {bad}")
    return text


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "varlen",
    hf_assets_path: str | None = None,
) -> Mistral3Model.Config:
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"Unknown Mistral 3 flavor {flavor!r}: {MODEL_FLAVORS}")
    text = _load_text_config(flavor, hf_assets_path)
    max_context_len = text["max_position_embeddings"]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )

    dim = text["hidden_size"]
    vocab_size = text["vocab_size"]
    head_dim = text["head_dim"]
    eps = text["rms_norm_eps"]
    # transformers 5 saves rope_theta inside rope_parameters.
    theta = text.get("rope_theta") or text["rope_parameters"]["rope_theta"]
    std = text["initializer_range"]
    enable_sp = parallelism.enable_sequence_parallel
    linear_init = {"weight": partial(nn.init.trunc_normal_, std=std)}
    # As HF: the pad token's embedding row gets no gradient.
    pad_token_id = text.get("pad_token_id")
    layers = _build_llama3_layers(
        n_layers=text["num_hidden_layers"],
        dim=dim,
        n_heads=text["num_attention_heads"],
        n_kv_heads=text["num_key_value_heads"],
        head_dim=head_dim,
        hidden_dim=text["intermediate_size"],
        norm_eps=eps,
        rope=ComplexRoPE.Config(
            dim=head_dim, max_context_length=context_len, theta=theta
        ),
        attn_backend=attn_backend,
        enable_sp=enable_sp,
    )
    norm = RMSNorm.Config(
        normalized_shape=dim,
        eps=eps,
        param_init=_NORM_INIT,
        sharding_config=norm_sharding_config(enable_sp=enable_sp),
    )
    rope_hf = text.get("rope_parameters") or text.get("rope_scaling") or {}
    if rope_hf.get("rope_type") == "yarn":
        norm = _use_hf_yarn_layers(
            layers, rope_hf, head_dim=head_dim, theta=theta, context_len=context_len
        )
    return Mistral3Model.Config(
        max_context_length=context_len,
        dim=dim,
        vocab_size=vocab_size,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            padding_idx=pad_token_id,
            param_init={"weight": partial(nn.init.normal_, std=std)},
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=norm,
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=linear_init,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
    )


def _use_hf_yarn_layers(
    layers: list,
    rope_hf: dict[str, Any],
    *,
    head_dim: int,
    theta: float,
    context_len: int,
):
    """HF Ministral3 (Mistral Medium 3.5): YaRN RoPE rotating halves in the
    activation dtype, and norms whose weight multiplies in that dtype. Both are
    the Mistral 4 modules. Edits ``layers`` and returns the root norm."""
    # Imported here: models.mistral4 imports this package's state dict adapter.
    from torchtitan.models.mistral4.model import Mistral4RMSNorm, Mistral4RoPE

    factor = rope_hf["factor"]
    # transformers' yarn attention_factor; mscale_all_dim is 0 in the release, so
    # the softmax scale stays 1/sqrt(head_dim).
    if rope_hf.get("mscale_all_dim"):
        raise ValueError("Mistral 3 does not support rope mscale_all_dim")
    attention_factor = rope_hf.get("attention_factor")
    if attention_factor is None:
        attention_factor = 1.0 if factor <= 1 else 0.1 * math.log(factor) + 1.0
    rope = Mistral4RoPE.Config(
        dim=head_dim,
        max_context_length=context_len,
        theta=theta,
        factor=factor,
        beta_fast=rope_hf.get("beta_fast") or 32,
        beta_slow=rope_hf.get("beta_slow") or 1,
        original_max_position_embeddings=rope_hf["original_max_position_embeddings"],
        attention_factor_scale=attention_factor,
        truncate=rope_hf.get("truncate", True),
        interleave=False,
        sharding_config=rope_cache_sharding_config(),
    )
    for layer in layers:
        layer.attention.rope = rope
        for name in ("attention_norm", "ffn_norm"):
            old = getattr(layer, name)
            setattr(
                layer,
                name,
                Mistral4RMSNorm.Config(
                    normalized_shape=old.normalized_shape,
                    eps=old.eps,
                    param_init=old.param_init,
                    sharding_config=old.sharding_config,
                ),
            )
    last = layers[-1].ffn_norm
    return Mistral4RMSNorm.Config(
        normalized_shape=last.normalized_shape,
        eps=last.eps,
        param_init=last.param_init,
        sharding_config=last.sharding_config,
    )
