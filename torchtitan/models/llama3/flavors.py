# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Llama 3 model flavors."""

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import (
    ComplexRoPE,
    compute_ffn_hidden_dim,
    Linear,
    RMSNorm,
    RoPE,
    TransformerBlock,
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
from torchtitan.models.common.param_init import depth_scaled_std, skip_param_init
from torchtitan.models.common.rope import Llama3ScalingConfig
from .model import Llama3Model, Llama3TransformerBlock

__all__ = [
    "Llama3Model",
    "MODEL_FLAVORS",
    "build_model_config",
]


_LINEAR_INIT = {
    "weight": partial(nn.init.trunc_normal_, std=0.02),
    "bias": nn.init.zeros_,
}
_NORM_INIT = {"weight": nn.init.ones_}
_EMBEDDING_INIT = {"weight": partial(nn.init.normal_, std=1.0)}
_EMBEDDING_SKIP_INIT = {"weight": skip_param_init}


def _output_linear_init(dim: int) -> dict[str, Callable]:
    s = dim**-0.5
    return {
        "weight": partial(nn.init.trunc_normal_, std=s, a=-3 * s, b=3 * s),
        "bias": nn.init.zeros_,
    }


def _depth_init(layer_id: int) -> dict[str, Callable]:
    return {
        "weight": partial(nn.init.trunc_normal_, std=depth_scaled_std(0.02, layer_id)),
        "bias": nn.init.zeros_,
    }


def _build_llama3_layers(
    *,
    n_layers: int,
    dim: int,
    n_heads: int,
    hidden_dim: int,
    rope: RoPE.Config,
    n_kv_heads: int | None = None,
    attn_backend: str,
    enable_sp: bool,
    norm_eps: float = 1e-5,
    head_dim: int | None = None,
) -> list[TransformerBlock.Config]:
    """Build sharded per-layer TransformerBlock configs with depth-scaled inits."""
    inner_attention = get_attention_config(attn_backend)
    norm_sharding = norm_sharding_config(enable_sp=enable_sp)
    layers = []
    for layer_id in range(n_layers):
        layers.append(
            Llama3TransformerBlock.Config(
                attention_norm=RMSNorm.Config(
                    normalized_shape=dim,
                    eps=norm_eps,
                    param_init=_NORM_INIT,
                    sharding_config=norm_sharding,
                ),
                ffn_norm=RMSNorm.Config(
                    normalized_shape=dim,
                    eps=norm_eps,
                    param_init=_NORM_INIT,
                    sharding_config=norm_sharding,
                ),
                attention=make_gqa_config(
                    dim=dim,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    wqkv_param_init=_LINEAR_INIT,
                    wo_param_init=_depth_init(layer_id),
                    inner_attention=inner_attention,
                    rope=rope,
                    enable_sp=enable_sp,
                ),
                feed_forward=make_ffn_config(
                    dim=dim,
                    hidden_dim=hidden_dim,
                    w13_param_init=_LINEAR_INIT,
                    w2_param_init=_depth_init(layer_id),
                    enable_sp=enable_sp,
                ),
            )
        )
    return layers


def _debugmodel(
    attn_backend: str,
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
    n_heads: int = 16,
) -> Llama3Model.Config:
    dim = 256
    n_layers = 6
    return Llama3Model.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=2048,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=2048,
            embedding_dim=dim,
            param_init=_EMBEDDING_INIT,
            sharding_config=token_embedding_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        norm=RMSNorm.Config(
            normalized_shape=dim,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=2048,
            param_init=_output_linear_init(dim),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=_build_llama3_layers(
            n_layers=n_layers,
            dim=dim,
            n_heads=n_heads,
            hidden_dim=compute_ffn_hidden_dim(dim, multiple_of=256),
            rope=ComplexRoPE.Config(
                dim=dim // n_heads,
                max_context_length=seq_len,
                theta=500000,
                scaling=Llama3ScalingConfig(),
            ),
            attn_backend=attn_backend,
            enable_sp=parallelism.enable_sequence_parallel,
        ),
    )


def _1b(
    attn_backend: str,
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> Llama3Model.Config:
    dim = 2048
    n_heads = 32
    n_kv_heads = 8
    n_layers = 16
    vocab_size = 128256
    return Llama3Model.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        enable_weight_tying=True,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init=_EMBEDDING_SKIP_INIT,
            sharding_config=token_embedding_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        norm=RMSNorm.Config(
            normalized_shape=dim,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_output_linear_init(dim),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=_build_llama3_layers(
            n_layers=n_layers,
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            hidden_dim=compute_ffn_hidden_dim(
                dim, multiple_of=1024, ffn_dim_multiplier=1.5
            ),
            rope=ComplexRoPE.Config(
                dim=dim // n_heads,
                max_context_length=seq_len,
                theta=500000,
                # Llama 3.2 extends context with a 32x factor (Llama 3.1 uses 8x).
                scaling=Llama3ScalingConfig(factor=32.0),
            ),
            attn_backend=attn_backend,
            enable_sp=parallelism.enable_sequence_parallel,
        ),
    )


def _3b(
    attn_backend: str,
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> Llama3Model.Config:
    dim = 3072
    n_heads = 24
    n_kv_heads = 8
    n_layers = 28
    vocab_size = 128256
    return Llama3Model.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        enable_weight_tying=True,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init=_EMBEDDING_SKIP_INIT,
            sharding_config=token_embedding_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        norm=RMSNorm.Config(
            normalized_shape=dim,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_output_linear_init(dim),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=_build_llama3_layers(
            n_layers=n_layers,
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            hidden_dim=compute_ffn_hidden_dim(
                dim, multiple_of=1024, ffn_dim_multiplier=1.0
            ),
            rope=ComplexRoPE.Config(
                dim=dim // n_heads,
                max_context_length=seq_len,
                theta=500000,
                # Llama 3.2 extends context with a 32x factor (Llama 3.1 uses 8x).
                scaling=Llama3ScalingConfig(factor=32.0),
            ),
            attn_backend=attn_backend,
            enable_sp=parallelism.enable_sequence_parallel,
        ),
    )


def _8b(
    attn_backend: str,
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> Llama3Model.Config:
    dim = 4096
    n_heads = 32
    n_kv_heads = 8
    n_layers = 32
    vocab_size = 128256
    return Llama3Model.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init=_EMBEDDING_INIT,
            sharding_config=token_embedding_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        norm=RMSNorm.Config(
            normalized_shape=dim,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_output_linear_init(dim),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=_build_llama3_layers(
            n_layers=n_layers,
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            hidden_dim=compute_ffn_hidden_dim(
                dim, multiple_of=1024, ffn_dim_multiplier=1.3
            ),
            rope=ComplexRoPE.Config(
                dim=dim // n_heads,
                max_context_length=seq_len,
                theta=500000,
                scaling=Llama3ScalingConfig(),
            ),
            attn_backend=attn_backend,
            enable_sp=parallelism.enable_sequence_parallel,
        ),
    )


def _70b(
    attn_backend: str,
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> Llama3Model.Config:
    dim = 8192
    n_heads = 64
    n_kv_heads = 8
    n_layers = 80
    vocab_size = 128256
    return Llama3Model.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init=_EMBEDDING_INIT,
            sharding_config=token_embedding_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        norm=RMSNorm.Config(
            normalized_shape=dim,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_output_linear_init(dim),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=_build_llama3_layers(
            n_layers=n_layers,
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            hidden_dim=compute_ffn_hidden_dim(
                dim, multiple_of=4096, ffn_dim_multiplier=1.3
            ),
            rope=ComplexRoPE.Config(
                dim=dim // n_heads,
                max_context_length=seq_len,
                theta=500000,
                scaling=Llama3ScalingConfig(),
            ),
            attn_backend=attn_backend,
            enable_sp=parallelism.enable_sequence_parallel,
        ),
    )


def _405b(
    attn_backend: str,
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> Llama3Model.Config:
    dim = 16384
    n_heads = 128
    n_kv_heads = 8
    n_layers = 126
    vocab_size = 128256
    return Llama3Model.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init=_EMBEDDING_INIT,
            sharding_config=token_embedding_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        norm=RMSNorm.Config(
            normalized_shape=dim,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(
                enable_sp=parallelism.enable_sequence_parallel
            ),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_output_linear_init(dim),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=_build_llama3_layers(
            n_layers=n_layers,
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            hidden_dim=compute_ffn_hidden_dim(
                dim, multiple_of=4096, ffn_dim_multiplier=1.2
            ),
            rope=ComplexRoPE.Config(
                dim=dim // n_heads,
                max_context_length=seq_len,
                theta=500000,
                scaling=Llama3ScalingConfig(),
            ),
            attn_backend=attn_backend,
            enable_sp=parallelism.enable_sequence_parallel,
        ),
    )


def _llama_arch(
    attn_backend: str,
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
    n_kv_heads: int,
    vocab_size: int,
    hidden_dim: int,
    theta: float,
    norm_eps: float,
    dim: int = 4096,
    n_heads: int = 32,
    n_layers: int = 32,
    head_dim: int | None = None,
    tie_weights: bool = False,
    scaling: Llama3ScalingConfig | None = None,
) -> Llama3Model.Config:
    """Other releases of the Llama architecture, without RoPE scaling."""
    head_dim = head_dim or dim // n_heads
    enable_sp = parallelism.enable_sequence_parallel
    return Llama3Model.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        enable_weight_tying=tie_weights,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init=_EMBEDDING_INIT,
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=RMSNorm.Config(
            normalized_shape=dim,
            eps=norm_eps,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(enable_sp=enable_sp),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_output_linear_init(dim),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=_build_llama3_layers(
            n_layers=n_layers,
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            hidden_dim=hidden_dim,
            norm_eps=norm_eps,
            rope=ComplexRoPE.Config(
                dim=head_dim,
                max_context_length=seq_len,
                theta=theta,
                scaling=scaling,
            ),
            attn_backend=attn_backend,
            enable_sp=enable_sp,
        ),
    )


HF_CONFIG_FLAVOR = "hf_config"
"""Any HF ``LlamaForCausalLM`` checkpoint without biases, sized by its config.json:
EuroLLM, Teuken, Salamandra and ALIA. Not in ``MODEL_FLAVORS``: it needs
``hf_assets_path``."""


def _hf_config_kwargs(hf: dict[str, Any]) -> dict[str, Any]:
    """``_llama_arch`` arguments for a config.json, rejecting what it would ignore."""
    # transformers 5 saves ``rope_parameters``; older files keep the two older keys.
    rope = hf.get("rope_parameters") or {
        "rope_theta": hf.get("rope_theta", 10000.0),
        **(hf.get("rope_scaling") or {}),
    }
    rope_type = rope.get("rope_type", "default")
    unsupported = {
        "model_type": hf.get("model_type") != "llama",
        "attention_bias": hf.get("attention_bias", False),
        "mlp_bias": hf.get("mlp_bias", False),
        "attention_dropout": hf.get("attention_dropout", 0.0),
        "hidden_act": hf.get("hidden_act", "silu") != "silu",
        "rope_type": rope_type not in ("default", "llama3"),
    }
    if bad := [name for name, value in unsupported.items() if value]:
        raise NotImplementedError(f"Unsupported Llama config settings: {bad}")
    scaling = None
    if rope_type == "llama3":
        scaling = Llama3ScalingConfig(
            factor=rope["factor"],
            low_freq_factor=rope["low_freq_factor"],
            high_freq_factor=rope["high_freq_factor"],
            original_max_position_embeddings=rope["original_max_position_embeddings"],
        )
    dim, n_heads = hf["hidden_size"], hf["num_attention_heads"]
    return {
        "dim": dim,
        "n_heads": n_heads,
        "head_dim": hf.get("head_dim") or dim // n_heads,
        "n_layers": hf["num_hidden_layers"],
        "n_kv_heads": hf.get("num_key_value_heads") or n_heads,
        "vocab_size": hf["vocab_size"],
        "hidden_dim": hf["intermediate_size"],
        "theta": rope["rope_theta"],
        "norm_eps": hf["rms_norm_eps"],
        "tie_weights": hf.get("tie_word_embeddings", False),
        "scaling": scaling,
    }


MODEL_FLAVORS = {
    "debugmodel": (_debugmodel, 131072),
    # Preserve the debug model's dimensions and QKV GEMM shape, but use
    # 32-wide heads so MXFP8 weight-scale tiles align with head boundaries.
    "debugmodel_mxfp8": (partial(_debugmodel, n_heads=8), 131072),
    "1B": (_1b, 131072),
    "3B": (_3b, 131072),
    "8B": (_8b, 131072),
    "70B": (_70b, 131072),
    "405B": (_405b, 131072),
    "llm-jp-4-8B": (
        partial(
            _llama_arch,
            n_kv_heads=8,
            vocab_size=196608,
            hidden_dim=14336,
            theta=500000,
            norm_eps=1e-6,
        ),
        65536,
    ),
    "sarashina2-7B": (
        partial(
            _llama_arch,
            n_kv_heads=32,
            vocab_size=102400,
            hidden_dim=11008,
            theta=10000,
            norm_eps=1e-5,
        ),
        4096,
    ),
    "sarashina2-70B": (
        partial(
            _llama_arch,
            dim=8192,
            n_heads=64,
            n_layers=80,
            n_kv_heads=8,
            vocab_size=102400,
            hidden_dim=28672,
            theta=10000,
            norm_eps=1e-5,
        ),
        8192,
    ),
    # Llama-3.3-Swallow-70B-Instruct releases ``rope_scaling: null``, unlike
    # Llama 3.3 and the Swallow base model, which use the "70B" flavor.
    "swallow-70B-instruct": (
        partial(
            _llama_arch,
            dim=8192,
            n_heads=64,
            n_layers=80,
            n_kv_heads=8,
            vocab_size=128256,
            hidden_dim=28672,
            theta=500000,
            norm_eps=1e-5,
        ),
        131072,
    ),
    "smollm2-1.7B": (
        partial(
            _llama_arch,
            dim=2048,
            n_layers=24,
            n_kv_heads=32,
            vocab_size=49152,
            hidden_dim=8192,
            theta=130000,
            norm_eps=1e-5,
            tie_weights=True,
        ),
        8192,
    ),
    "falcon3-10B": (
        partial(
            _llama_arch,
            dim=3072,
            n_heads=12,
            head_dim=256,
            n_layers=40,
            n_kv_heads=4,
            vocab_size=131072,
            hidden_dim=23040,
            theta=1000042,
            norm_eps=1e-6,
        ),
        32768,
    ),
}


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "varlen",
    hf_assets_path: str | None = None,
) -> Llama3Model.Config:
    """Build ``flavor``. Only ``HF_CONFIG_FLAVOR`` reads ``hf_assets_path``."""
    if flavor == HF_CONFIG_FLAVOR:
        if hf_assets_path is None:
            raise ValueError(f"{flavor} reads config.json: pass hf_assets_path")
        with open(Path(hf_assets_path) / "config.json") as f:
            hf = json.load(f)
        get_config = partial(_llama_arch, **_hf_config_kwargs(hf))
        max_context_len = hf["max_position_embeddings"]
    else:
        get_config, max_context_len = MODEL_FLAVORS[flavor]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )
    config = get_config(
        attn_backend=attn_backend,
        seq_len=context_len,
        parallelism=parallelism,
    )
    return config
