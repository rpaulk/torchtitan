# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mistral 3 text model: the Llama 3 decoder with a head_dim of its own.

Every model setting is read from the checkpoint's config.json.

"15B" is ServiceNow's Apriel 1.6 15B (text model): a Mistral Nemo 12B deepened to
48 layers and trained on, released as a ``llava`` checkpoint with a Pixtral tower.

"devstral2_small_24B" is Devstral Small 2 (HF ``ministral3``): YaRN RoPE with
llama-4 query scaling, and matmuls and SiLU rounded as HF's in bf16.

"medium3_5_128B" is Mistral Medium 3.5 (not verified, see MISTRAL3.md): the
same ``ministral3`` text layers. ``mistral3_multimodal`` adds the Pixtral tower.
"""

import json
import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import (
    ColumnParallelLinear,
    ComplexRoPE,
    Linear,
    RMSNorm,
    VocabParallelEmbedding,
)
from torchtitan.models.common.activation import BinaryActivationFn
from torchtitan.models.common.decoder_sharding import (
    lm_head_sharding_config,
    norm_sharding_config,
    rope_cache_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.norm import InputDtypeRMSNorm
from torchtitan.models.gemma4.model import Gemma4GateUpLinear, Gemma4QKVLinear
from torchtitan.models.llama3.flavors import build_llama3_layers
from torchtitan.models.llama3.model import Llama3Model
from torchtitan.models.mistral4.model import Mistral4RoPE
from .mistral3_state_dict_adapter import Mistral3StateDictAdapter

__all__ = ["Mistral3Model", "MODEL_FLAVORS", "build_model_config"]


class Mistral3SiluGLU(BinaryActivationFn):
    """``silu(gate) * up`` in the activation dtype, as HF. SwiGLU computes in fp32."""

    @dataclass(kw_only=True, slots=True)
    class Config(BinaryActivationFn.Config):
        pass

    def __init__(self, config: Config) -> None:
        pass

    def _activation_fn(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return F.silu(gate) * up


class Mistral3RoPE(Mistral4RoPE):
    """HF Ministral3: YaRN RoPE, then llama-4 query scaling by document position."""

    @dataclass(kw_only=True, slots=True)
    class Config(Mistral4RoPE.Config):
        llama_4_scaling_beta: float = 0.0

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query, key = super().forward(query, key, positions)
        cfg = self.config
        # pyrefly: ignore [missing-attribute]
        if cfg.llama_4_scaling_beta:
            # 1 below original_max_position_embeddings.
            steps = torch.floor(
                positions.reshape(-1)
                # pyrefly: ignore [missing-attribute]
                / cfg.original_max_position_embeddings
            )
            # log(1 + x), not log1p, as HF computes it.
            log_steps = torch.log(1 + steps)  # noqa: TOR106
            # pyrefly: ignore [unsupported-operation]
            scale = 1 + cfg.llama_4_scaling_beta * log_steps
            query = query * scale.to(query.dtype)[:, None, None]
        return query, key


class Mistral3Model(Llama3Model):
    state_dict_adapter_cls = Mistral3StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Llama3Model.Config):
        dim: int = 5120
        vocab_size: int = 131072


_NORM_INIT = {"weight": nn.init.ones_}

MODEL_FLAVORS = ("24B", "15B", "devstral2_small_24B", "medium3_5_128B")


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
    unsupported = {
        "rope_type": rope.get("rope_type", "default")
        not in (
            ("default", "yarn")
            if flavor in ("devstral2_small_24B", "medium3_5_128B")
            else ("default",)
        ),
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
    if pad_token_id is None and text.get("model_type") == "ministral3":
        pad_token_id = 11  # transformers' Ministral3Config default (Devstral 2)
    norm = RMSNorm.Config(
        normalized_shape=dim,
        eps=eps,
        param_init=_NORM_INIT,
        sharding_config=norm_sharding_config(enable_sp=enable_sp),
    )
    layers = build_llama3_layers(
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
    rope_hf = text.get("rope_parameters") or text.get("rope_scaling") or {}
    if rope_hf.get("rope_type") == "yarn":
        norm = _use_hf_yarn_layers(
            layers,
            rope_hf,
            head_dim=head_dim,
            theta=theta,
            context_len=context_len,
            linear_init=linear_init,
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
    linear_init: dict,
):
    """HF Ministral3 (Devstral Small 2, Mistral Medium 3.5): YaRN RoPE rotating halves in the
    activation dtype with llama-4 query scaling, norms whose weight multiplies in
    that dtype, separate Q, K, V, gate and up matmuls, and SiLU in the activation
    dtype. Edits ``layers`` and returns the root norm."""
    factor = rope_hf["factor"]
    # transformers' yarn attention_factor, multiplied into cos and sin. HF
    # Ministral3 keeps the softmax scale at 1/sqrt(head_dim).
    attention_factor = rope_hf.get("attention_factor")
    if attention_factor is None:

        def mscale_of(scale: float) -> float:
            return 1.0 if factor <= 1 else 0.1 * scale * math.log(factor) + 1.0

        mscale, mscale_all = rope_hf.get("mscale"), rope_hf.get("mscale_all_dim")
        attention_factor = (
            mscale_of(mscale) / mscale_of(mscale_all)
            if mscale and mscale_all
            else mscale_of(1.0)
        )
    rope = Mistral3RoPE.Config(
        llama_4_scaling_beta=rope_hf.get("llama_4_scaling_beta") or 0.0,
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
        fused = layer.attention.qkv_linear
        hd, wqkv = fused.head_dim, fused.wqkv

        def projection(heads: int) -> ColumnParallelLinear.Config:
            return ColumnParallelLinear.Config(
                in_features=wqkv.in_features,
                out_features=heads * hd,
                param_init=linear_init,
                sharding_config=wqkv.sharding_config,
            )

        layer.attention.qkv_linear = Gemma4QKVLinear.Config(
            head_dim=hd,
            wq=projection(fused.n_heads),
            wk=projection(fused.n_kv_heads),
            wv=projection(fused.n_kv_heads),
        )
        ffn = layer.feed_forward
        ffn.activation_fn = Mistral3SiluGLU.Config()
        ffn.w13 = Gemma4GateUpLinear.Config(
            in_features=ffn.w13.in_features,
            out_features=ffn.w13.out_features,
            num_linears=2,
            param_init=ffn.w13.param_init,
            sharding_config=ffn.w13.sharding_config,
        )
        for name in ("attention_norm", "ffn_norm"):
            old = getattr(layer, name)
            setattr(
                layer,
                name,
                InputDtypeRMSNorm.Config(
                    normalized_shape=old.normalized_shape,
                    eps=old.eps,
                    param_init=old.param_init,
                    sharding_config=old.sharding_config,
                ),
            )
    last = layers[-1].ffn_norm
    return InputDtypeRMSNorm.Config(
        normalized_shape=last.normalized_shape,
        eps=last.eps,
        param_init=last.param_init,
        sharding_config=last.sharding_config,
    )
