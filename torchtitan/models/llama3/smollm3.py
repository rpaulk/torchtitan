# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SmolLM3: Llama 3's decoder in which every Nth layer has no positional encoding.

The blocks are Llama 3's; which layers use RoPE, and which of the others use a
sliding window, is decided per layer. Every setting is read from the
checkpoint's config.json.
"""

import dataclasses
import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import (
    ComplexRoPE,
    Linear,
    RMSNorm,
    VocabParallelEmbedding,
)
from torchtitan.models.common.attention import (
    FlexInnerAttention,
    InnerAttention,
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
from torchtitan.models.common.param_init import depth_scaled_std
from torchtitan.models.llama3.model import Llama3Model, Llama3TransformerBlock

__all__ = ["SmolLM3Model", "MODEL_FLAVORS", "build_model_config", "make_model_config"]


class SmolLM3Model(Llama3Model):
    # HF names its weights and lays out Q/K exactly as HF Llama does, so the
    # inherited Llama3StateDictAdapter applies.

    @dataclass(kw_only=True, slots=True)
    class Config(Llama3Model.Config):
        dim: int = 2048
        vocab_size: int = 128256


# Released sizes: every setting is read from the checkpoint's config.json.
MODEL_FLAVORS = ("3B",)

_NORM_INIT: dict[str, Callable] = {"weight": nn.init.ones_}


def _init_embedding(weight: torch.Tensor, *, std: float, pad_id: int | None) -> None:
    """As HF: std ``initializer_range`` and a zero row for the pad token."""
    nn.init.normal_(weight, std=std)
    if pad_id is not None:
        with torch.no_grad():
            weight[pad_id].zero_()


def _inner_attention(backend: str, window: int | None) -> InnerAttention.Config:
    inner = get_attention_config(backend)
    if window is None:
        return inner
    if isinstance(inner, FlexInnerAttention.Config):
        return SlidingWindowFlexInnerAttention.Config(
            block_size=inner.block_size,
            kernel_options=inner.kernel_options,
            sliding_window_size=window,
        )
    return SlidingWindowVarlenInnerAttention.Config(
        **{f.name: getattr(inner, f.name) for f in dataclasses.fields(inner)},
        sliding_window_size=window,
    )


def _check_supported(hf: dict[str, Any], rope: dict[str, Any]) -> None:
    """Reject config.json settings this port would otherwise silently ignore."""
    unsupported: dict[str, Any] = {
        "attention_bias": hf.get("attention_bias", False),
        "mlp_bias": hf.get("mlp_bias", False),
        "attention_dropout": hf.get("attention_dropout", 0.0),
        "hidden_act": hf.get("hidden_act", "silu") != "silu",
        "rope_type": rope.get("rope_type", "default") != "default",
    }
    if bad := [name for name, value in unsupported.items() if value]:
        raise NotImplementedError(f"Unsupported SmolLM3 config settings: {bad}")


def make_model_config(
    hf: dict[str, Any],
    attn_backend: str = "flex",
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> SmolLM3Model.Config:
    """Build the model config from the contents of a HF SmolLM3 config.json."""
    # transformers 5 saves ``rope_parameters``; released files have the older keys.
    rope_hf = hf.get("rope_parameters") or {
        "rope_theta": hf.get("rope_theta"),
        **(hf.get("rope_scaling") or {}),
    }
    _check_supported(hf, rope_hf)
    dim = hf["hidden_size"]
    n_layers = hf["num_hidden_layers"]
    n_heads = hf["num_attention_heads"]
    n_kv_heads = hf["num_key_value_heads"]
    head_dim = hf.get("head_dim") or dim // n_heads
    std = hf["initializer_range"]
    interval = hf.get("no_rope_layer_interval", 4)
    # 1: the layer uses RoPE; 0: it has no positional encoding.
    use_rope = hf.get("no_rope_layers") or [
        int((i + 1) % interval != 0) for i in range(n_layers)
    ]
    window = hf.get("sliding_window") if hf.get("use_sliding_window") else None
    layer_types = hf.get("layer_types") or [
        "sliding_attention" if window and not rope else "full_attention"
        for rope in use_rope
    ]
    vocab_size = hf["vocab_size"]
    pad_id = hf.get("pad_token_id")

    enable_sp = parallelism.enable_sequence_parallel
    norm = RMSNorm.Config(
        normalized_shape=dim,
        eps=hf["rms_norm_eps"],
        param_init=_NORM_INIT,
        sharding_config=norm_sharding_config(enable_sp=enable_sp),
    )
    linear_init: dict[str, Callable] = {
        "weight": partial(nn.init.trunc_normal_, std=std)
    }
    rope = ComplexRoPE.Config(
        dim=head_dim, max_context_length=seq_len, theta=rope_hf["rope_theta"]
    )
    layers = []
    for i in range(n_layers):
        depth_init: dict[str, Callable] = {
            "weight": partial(nn.init.trunc_normal_, std=depth_scaled_std(std, i))
        }
        sliding = layer_types[i] == "sliding_attention"
        layers.append(
            Llama3TransformerBlock.Config(
                attention=make_gqa_config(
                    dim=dim,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    wqkv_param_init=linear_init,
                    wo_param_init=depth_init,
                    inner_attention=_inner_attention(
                        attn_backend, window if sliding else None
                    ),
                    rope=rope if use_rope[i] else None,
                    enable_sp=enable_sp,
                ),
                attention_norm=norm,
                ffn_norm=norm,
                feed_forward=make_ffn_config(
                    dim=dim,
                    hidden_dim=hf["intermediate_size"],
                    w13_param_init=linear_init,
                    w2_param_init=depth_init,
                    enable_sp=enable_sp,
                ),
            )
        )

    return SmolLM3Model.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        enable_weight_tying=hf.get("tie_word_embeddings", True),
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            padding_idx=pad_id,
            param_init={"weight": partial(_init_embedding, std=std, pad_id=pad_id)},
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


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> SmolLM3Model.Config:
    """Build ``flavor`` from ``hf_assets_path``/config.json."""
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"Unknown SmolLM3 flavor {flavor!r}: {tuple(MODEL_FLAVORS)}")
    if hf_assets_path is None:
        raise ValueError(
            f"SmolLM3 {flavor} reads its settings from config.json: pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        hf = json.load(f)
    max_context_len = hf["max_position_embeddings"]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )
    return make_model_config(
        hf, attn_backend, seq_len=context_len, parallelism=parallelism
    )
