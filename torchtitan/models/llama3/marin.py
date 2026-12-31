# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Stanford Marin 8B (base and instruct): the Llama 3 decoder.

Every model setting is read from the checkpoint's config.json. Marin 32B is the
Qwen3 decoder, in ``models/qwen3/marin.py``; it shares the config.json readers
here.
"""

import json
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
    token_embedding_sharding_config,
)
from torchtitan.models.common.rope import Llama3ScalingConfig
from torchtitan.models.llama3.flavors import build_llama3_layers
from torchtitan.models.llama3.model import Llama3Model

__all__ = [
    "MODEL_FLAVORS",
    "build_model_config",
    "decoder_fields",
    "load_hf_config",
    "rope_settings",
]

_NORM_INIT = {"weight": nn.init.ones_}

MODEL_FLAVORS = ("8B",)


def load_hf_config(
    flavor: str, hf_assets_path: str | None, *, model_type: str
) -> dict[str, Any]:
    """The checkpoint's config.json, checked to be a ``model_type`` Marin."""
    if hf_assets_path is None:
        raise ValueError(
            f"Marin {flavor} reads its settings from config.json: pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        config = json.load(f)
    if config["model_type"] != model_type:
        raise ValueError(
            f"Marin {flavor} is a {model_type!r} checkpoint, "
            f"{hf_assets_path} holds {config['model_type']!r}"
        )
    unsupported = {
        "hidden_act": config["hidden_act"] != "silu",
        "tie_word_embeddings": config.get("tie_word_embeddings", False),
        "attention_bias": config.get("attention_bias", False),
        "mlp_bias": config.get("mlp_bias", False),
        "sliding_window": bool(config.get("use_sliding_window"))
        or "sliding_attention" in (config.get("layer_types") or ()),
    }
    if bad := [name for name, is_bad in unsupported.items() if is_bad]:
        raise ValueError(f"Marin does not support these config.json values: {bad}")
    return config


def rope_settings(config: dict[str, Any]) -> tuple[float, Llama3ScalingConfig | None]:
    """Theta and frequency scaling, in the released or the transformers 5 layout."""
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    theta = config.get("rope_theta") or rope["rope_theta"]
    rope_type = rope.get("rope_type", "default")
    if rope_type == "default":
        return theta, None
    if rope_type != "llama3":
        raise ValueError(f"Marin does not support rope_type {rope_type!r}")
    return theta, Llama3ScalingConfig(
        factor=rope["factor"],
        low_freq_factor=rope["low_freq_factor"],
        high_freq_factor=rope["high_freq_factor"],
        original_max_position_embeddings=rope["original_max_position_embeddings"],
    )


def decoder_fields(
    config: dict[str, Any], *, context_len: int, enable_sp: bool
) -> dict[str, Any]:
    """The Decoder.Config fields that do not depend on the layer type."""
    dim = config["hidden_size"]
    vocab_size = config["vocab_size"]
    std = config["initializer_range"]
    return dict(
        max_context_length=context_len,
        dim=dim,
        vocab_size=vocab_size,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init={"weight": partial(nn.init.normal_, std=std)},
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=RMSNorm.Config(
            normalized_shape=dim,
            eps=config["rms_norm_eps"],
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(enable_sp=enable_sp),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init={"weight": partial(nn.init.trunc_normal_, std=std)},
            sharding_config=lm_head_sharding_config(),
        ),
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> Llama3Model.Config:
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"Unknown Marin flavor {flavor!r}: {MODEL_FLAVORS}")
    config = load_hf_config(flavor, hf_assets_path, model_type="llama")
    # The released max_position_embeddings (4096) is the training length. RoPE
    # reaches further, so a longer seq_len is allowed, as transformers allows it.
    context_len = seq_len or config["max_position_embeddings"]

    dim = config["hidden_size"]
    n_heads = config["num_attention_heads"]
    head_dim = config.get("head_dim") or dim // n_heads
    theta, scaling = rope_settings(config)
    enable_sp = parallelism.enable_sequence_parallel
    return Llama3Model.Config(
        layers=build_llama3_layers(
            n_layers=config["num_hidden_layers"],
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=config["num_key_value_heads"],
            head_dim=head_dim,
            hidden_dim=config["intermediate_size"],
            norm_eps=config["rms_norm_eps"],
            rope=ComplexRoPE.Config(
                dim=head_dim,
                max_context_length=context_len,
                theta=theta,
                scaling=scaling,
            ),
            attn_backend=attn_backend,
            enable_sp=enable_sp,
        ),
        **decoder_fields(config, context_len=context_len, enable_sp=enable_sp),
    )
