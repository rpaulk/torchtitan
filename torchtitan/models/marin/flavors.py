# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Marin flavors. Every model setting is read from the checkpoint's config.json.

The released checkpoints are ``LlamaForCausalLM`` (8B base and instruct) and
``Qwen3ForCausalLM`` (32B base). Both are Marin's own pretraining; only the
architectures follow Llama 3 and Qwen3.
"""

import json
from functools import partial
from pathlib import Path
from typing import Any

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.model import BaseModel
from torchtitan.models.common import (
    ComplexRoPE,
    Linear,
    RMSNorm,
    VocabParallelEmbedding,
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
from torchtitan.models.common.rope import Llama3ScalingConfig
from torchtitan.models.llama3.flavors import _build_llama3_layers
from torchtitan.models.llama3.model import Llama3Model
from torchtitan.models.qwen3.model import Qwen3Model, Qwen3TransformerBlock

from .model import MarinRoPE

__all__ = ["MODEL_FLAVORS", "build_model_config"]

_NORM_INIT = {"weight": nn.init.ones_}

# Flavor -> the checkpoint's model_type and layer count, to catch a wrong path.
_FLAVORS = {"8B": ("llama", 32), "32B": ("qwen3", 64)}
MODEL_FLAVORS = tuple(_FLAVORS)


def _load_config(flavor: str, hf_assets_path: str | None) -> dict[str, Any]:
    if hf_assets_path is None:
        raise ValueError(
            f"Marin {flavor} reads its settings from config.json: pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        config = json.load(f)
    model_type = _FLAVORS[flavor][0]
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


def _rope_settings(config: dict[str, Any]) -> tuple[float, Llama3ScalingConfig | None]:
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


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> BaseModel.Config:
    if flavor not in _FLAVORS:
        raise ValueError(f"Unknown Marin flavor {flavor!r}: {MODEL_FLAVORS}")
    config = _load_config(flavor, hf_assets_path)
    max_context_len = config["max_position_embeddings"]
    # The released max_position_embeddings (4096) is the training length. RoPE
    # reaches further, so a longer seq_len is allowed, as transformers allows it.
    context_len = seq_len or max_context_len

    dim = config["hidden_size"]
    vocab_size = config["vocab_size"]
    n_heads = config["num_attention_heads"]
    n_kv_heads = config["num_key_value_heads"]
    head_dim = config.get("head_dim") or dim // n_heads
    n_layers = config["num_hidden_layers"]
    eps = config["rms_norm_eps"]
    theta, scaling = _rope_settings(config)
    enable_sp = parallelism.enable_sequence_parallel
    std = config["initializer_range"]
    linear_init = {"weight": partial(nn.init.trunc_normal_, std=std)}

    def norm(size: int, *, sharded: bool = True) -> RMSNorm.Config:
        return RMSNorm.Config(
            normalized_shape=size,
            eps=eps,
            param_init=_NORM_INIT,
            sharding_config=(
                norm_sharding_config(enable_sp=enable_sp) if sharded else None
            ),
        )

    rope_cls = ComplexRoPE if config["model_type"] == "llama" else MarinRoPE
    rope = rope_cls.Config(
        dim=head_dim, max_context_length=context_len, theta=theta, scaling=scaling
    )
    if config["model_type"] == "llama":
        model_cls = Llama3Model
        layers = _build_llama3_layers(
            n_layers=n_layers,
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            hidden_dim=config["intermediate_size"],
            norm_eps=eps,
            rope=rope,
            attn_backend=attn_backend,
            enable_sp=enable_sp,
        )
    else:
        model_cls = Qwen3Model
        inner_attention = get_attention_config(attn_backend)
        layers = [
            Qwen3TransformerBlock.Config(
                attention_norm=norm(dim),
                ffn_norm=norm(dim),
                attention=make_gqa_config(
                    dim=dim,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    wqkv_param_init=linear_init,
                    wo_param_init=linear_init,
                    inner_attention=inner_attention,
                    rope=rope,
                    qk_norm=norm(head_dim, sharded=False),
                    enable_sp=enable_sp,
                ),
                feed_forward=make_ffn_config(
                    dim=dim,
                    hidden_dim=config["intermediate_size"],
                    w13_param_init=linear_init,
                    w2_param_init=linear_init,
                    enable_sp=enable_sp,
                ),
            )
            for _ in range(n_layers)
        ]
    return model_cls.Config(
        max_context_length=context_len,
        dim=dim,
        vocab_size=vocab_size,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init={"weight": partial(nn.init.normal_, std=std)},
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
