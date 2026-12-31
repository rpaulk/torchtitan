# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Phi-4: HF ``phi3`` architecture, which computes what Llama 3's decoder does.

It differs from Llama 3 in how the checkpoint stores weights (fused q/k/v and
gate/up projections), handled by the state dict adapter. Phi-4-mini also has a
partial LongRoPE (``phi4_rope.py``). Every setting is read from the checkpoint's
config.json.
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

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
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

from .phi4_rope import attention_scale, LongRoPE
from .phi4_state_dict_adapter import Phi4StateDictAdapter

__all__ = ["Phi4Model", "MODEL_FLAVORS", "build_model_config", "make_model_config"]


class Phi4Model(Llama3Model):
    state_dict_adapter_cls = Phi4StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Llama3Model.Config):
        dim: int = 5120
        vocab_size: int = 100352

    def parallelize(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
        local_compile: LocalCompileConfig,
        activation_remat: ActivationRematConfig | None,
        dump_folder: str,
    ) -> "Phi4Model":
        rope = next(iter(self.layers.values())).attention.rope
        if parallelism.context_parallel_degree > 1 and (
            # pyrefly: ignore [missing-attribute]
            isinstance(rope.config, LongRoPE.Config)
            and rope.config.uses_long_factor
        ):
            # Each rank would pick short or long frequencies from its own positions.
            raise ValueError("Phi-4 long-context LongRoPE has no CP yet.")
        return super().parallelize(
            parallelism_context=parallelism_context,
            precision=precision,
            parallelism=parallelism,
            local_compile=local_compile,
            activation_remat=activation_remat,
            dump_folder=dump_folder,
        )


# Released sizes: every setting is read from the checkpoint's config.json.
MODEL_FLAVORS = ("14B", "mini")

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


def _rope_parameters(hf: dict[str, Any]) -> dict[str, Any]:
    """RoPE settings from either config.json layout.

    transformers 5 saves ``rope_parameters``. Released files have ``rope_theta``
    and ``partial_rotary_factor`` at the top level, and name the type ``type``.
    """
    rope: dict[str, Any] = dict(
        hf.get("rope_parameters")
        or {
            "rope_theta": hf.get("rope_theta"),
            "partial_rotary_factor": hf.get("partial_rotary_factor", 1.0),
            **(hf.get("rope_scaling") or {}),
        }
    )
    rope_type = rope.get("rope_type") or rope.get("type") or "default"
    # HF's older names for LongRoPE.
    rope["rope_type"] = "longrope" if rope_type in ("su", "yarn") else rope_type
    return rope


def _check_supported(hf: dict[str, Any], rope: dict[str, Any]) -> None:
    """Reject config.json settings this port would otherwise silently ignore."""
    rope_type = rope["rope_type"]
    unsupported: dict[str, Any] = {
        "attention_bias": hf.get("attention_bias", False),
        "attention_dropout": hf.get("attention_dropout", 0.0),
        "embd_pdrop": hf.get("embd_pdrop", 0.0),
        "resid_pdrop": hf.get("resid_pdrop", 0.0),
        "hidden_act": hf.get("hidden_act", "silu") != "silu",
        "rope_type": rope_type not in ("default", "longrope"),
        "partial_rotary_factor": rope_type == "default"
        and rope.get("partial_rotary_factor", 1.0) != 1.0,
    }
    if bad := [name for name, value in unsupported.items() if value]:
        raise NotImplementedError(f"Unsupported Phi-4 config settings: {bad}")


def _rope_config(
    hf: dict[str, Any], rope: dict[str, Any], *, head_dim: int, seq_len: int
) -> ComplexRoPE.Config:
    if rope["rope_type"] == "default":
        return ComplexRoPE.Config(
            dim=head_dim, max_context_length=seq_len, theta=rope["rope_theta"]
        )
    max_len = hf["max_position_embeddings"]
    original = (
        rope.get("original_max_position_embeddings")
        or hf.get("original_max_position_embeddings")
        or max_len
    )
    return LongRoPE.Config(
        dim=int(head_dim * rope.get("partial_rotary_factor", 1.0)),
        max_context_length=seq_len,
        theta=rope["rope_theta"],
        short_factor=tuple(rope["short_factor"]),
        long_factor=tuple(rope["long_factor"]),
        original_seq_len=original,
        attention_scale=attention_scale(
            rope.get("factor") or max_len / original,
            original,
            rope.get("attention_factor"),
        ),
    )


def make_model_config(
    hf: dict[str, Any],
    attn_backend: str = "flex",
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> Phi4Model.Config:
    """Build the model config from the contents of a HF ``phi3`` config.json."""
    rope_hf = _rope_parameters(hf)
    _check_supported(hf, rope_hf)
    dim = hf["hidden_size"]
    n_layers = hf["num_hidden_layers"]
    n_heads = hf["num_attention_heads"]
    n_kv_heads = hf["num_key_value_heads"]
    head_dim = hf.get("head_dim") or dim // n_heads
    std = hf["initializer_range"]
    # HF applies one window, if set, to every layer.
    window = hf.get("sliding_window")
    # A window no shorter than the context never masks anything.
    if window is not None and window >= seq_len:
        window = None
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
    rope = _rope_config(hf, rope_hf, head_dim=head_dim, seq_len=seq_len)
    layers = []
    for i in range(n_layers):
        depth_init: dict[str, Callable] = {
            "weight": partial(nn.init.trunc_normal_, std=depth_scaled_std(std, i))
        }
        layers.append(
            Llama3TransformerBlock.Config(
                attention=make_gqa_config(
                    dim=dim,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    wqkv_param_init=linear_init,
                    wo_param_init=depth_init,
                    inner_attention=_inner_attention(attn_backend, window),
                    rope=rope,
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

    return Phi4Model.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        enable_weight_tying=hf.get("tie_word_embeddings", False),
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
) -> Phi4Model.Config:
    """Build ``flavor`` from ``hf_assets_path``/config.json."""
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"Unknown Phi-4 flavor {flavor!r}: {tuple(MODEL_FLAVORS)}")
    if hf_assets_path is None:
        raise ValueError(
            f"Phi-4 {flavor} reads its settings from config.json: pass hf_assets_path"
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
    config = make_model_config(
        hf, attn_backend, seq_len=context_len, parallelism=parallelism
    )
    rope = config.layers[0].attention.rope  # pyrefly: ignore [missing-attribute]
    if parallelism.context_parallel_degree > 1 and (
        isinstance(rope, LongRoPE.Config) and rope.uses_long_factor
    ):
        # Each rank would pick short or long frequencies from its own positions.
        raise ValueError("Phi-4 long-context LongRoPE has no CP yet.")
    return config
