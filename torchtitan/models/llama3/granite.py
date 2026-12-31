# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Granite (dense): the Llama 3 decoder with four extra scalars.

As in transformers' ``GraniteForCausalLM``:

* ``attention_multiplier`` is the softmax scale (it replaces 1/sqrt(head_dim));
* ``embedding_multiplier`` scales the token embeddings;
* ``residual_multiplier`` scales both residual branches of every block;
* ``logits_scaling`` divides the logits.

Released sizes read their settings from the checkpoint's config.json.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch_remat as remat

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import ComplexRoPE, RMSNorm
from torchtitan.models.common.attention import (
    FlexAttentionMetadata,
    GQAttention,
    VarlenAttentionMetadata,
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
from torchtitan.models.common.embedding import VocabParallelEmbedding
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.norm import residual_sum_and_norm
from torchtitan.models.llama3.model import Llama3Model, Llama3TransformerBlock

__all__ = ["GraniteModel", "MODEL_FLAVORS", "build_model_config", "make_model_config"]


class GraniteAttention(GQAttention):
    @dataclass(kw_only=True, slots=True)
    class Config(GQAttention.Config):
        attention_multiplier: float

    def __init__(self, config: Config):
        super().__init__(config)
        self.scaling = config.attention_multiplier


class GraniteEmbedding(VocabParallelEmbedding):
    @dataclass(kw_only=True, slots=True)
    class Config(VocabParallelEmbedding.Config):
        multiplier: float = 1.0

    def __init__(self, config: Config):
        super().__init__(config)
        self.multiplier = config.multiplier

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return super().forward(input) * self.multiplier


class GraniteLMHead(Linear):
    """``lm_head`` whose output is divided by ``logits_scaling``.

    Scaling here, not in the model's forward, also covers callers that apply
    ``lm_head`` themselves (chunked loss).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        logits_scaling: float = 1.0

    def __init__(self, config: Config):
        super().__init__(config)
        self.logits_scaling = config.logits_scaling

    # pyrefly: ignore [bad-param-name-override]
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x) / self.logits_scaling


class GraniteTransformerBlock(Llama3TransformerBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(Llama3TransformerBlock.Config):
        residual_multiplier: float = 1.0

    def __init__(self, config: Config):
        super().__init__(config)
        self.residual_multiplier = config.residual_multiplier

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ):
        del aux_loss_denominator, padding_mask
        attn_out = self.attention(self.attention_norm(x), attention_metadata, positions)
        remat.recompute_needs_tensor(attn_out)
        attn_out = attn_out * self.residual_multiplier
        h, ffn_input = residual_sum_and_norm(x, attn_out, self.ffn_norm)
        ffn_out = self.feed_forward(ffn_input)
        remat.recompute_needs_tensor(ffn_out)
        return h + ffn_out * self.residual_multiplier


class GraniteModel(Llama3Model):
    # HF names its weights and lays out Q/K exactly as HF Llama does, so the
    # inherited Llama3StateDictAdapter applies.

    @dataclass(kw_only=True, slots=True)
    class Config(Llama3Model.Config):
        dim: int = 2560
        vocab_size: int = 100352


_NORM_INIT: dict[str, Callable] = {"weight": nn.init.ones_}


def _init_embedding(weight: torch.Tensor, *, std: float, pad_token_id: int) -> None:
    """As HF: normal with ``initializer_range`` and a zero row for the pad token."""
    nn.init.normal_(weight, std=std)
    with torch.no_grad():
        weight[pad_token_id].zero_()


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
    head_dim: int | None = None,
    theta: float = 10_000_000,
    norm_eps: float = 1e-5,
    attention_multiplier: float,
    embedding_multiplier: float = 1.0,
    residual_multiplier: float = 1.0,
    logits_scaling: float = 1.0,
    initializer_range: float = 0.1,
    pad_token_id: int | None = None,
    tie_word_embeddings: bool = False,
) -> GraniteModel.Config:
    linear_init: dict[str, Callable] = {
        "weight": partial(nn.init.normal_, std=initializer_range)
    }
    enable_sp = parallelism.enable_sequence_parallel
    norm_sharding = norm_sharding_config(enable_sp=enable_sp)
    head_dim = head_dim or dim // n_heads

    def norm() -> RMSNorm.Config:
        return RMSNorm.Config(
            normalized_shape=dim,
            eps=norm_eps,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding,
        )

    rope = ComplexRoPE.Config(dim=head_dim, max_context_length=seq_len, theta=theta)
    gqa = make_gqa_config(
        dim=dim,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        wqkv_param_init=linear_init,
        wo_param_init=linear_init,
        inner_attention=get_attention_config(attn_backend),
        rope=rope,
        enable_sp=enable_sp,
    )
    attention = GraniteAttention.Config(
        attention_multiplier=attention_multiplier,
        n_heads=gqa.n_heads,
        n_kv_heads=gqa.n_kv_heads,
        head_dim=gqa.head_dim,
        dim=gqa.dim,
        qkv_linear=gqa.qkv_linear,
        wo=gqa.wo,
        inner_attention=gqa.inner_attention,
        rope=gqa.rope,
        sharding_config=gqa.sharding_config,
    )
    block = GraniteTransformerBlock.Config(
        residual_multiplier=residual_multiplier,
        attention=attention,
        attention_norm=norm(),
        ffn_norm=norm(),
        feed_forward=make_ffn_config(
            dim=dim,
            hidden_dim=hidden_dim,
            w13_param_init=linear_init,
            w2_param_init=linear_init,
            enable_sp=enable_sp,
        ),
    )
    if tie_word_embeddings:
        # The shared weight is initialized once, through lm_head.
        embedding_init: dict[str, Callable] = {"weight": lambda _: None}
    elif pad_token_id is None:
        embedding_init = linear_init
    else:
        embedding_init = {
            "weight": partial(
                _init_embedding, std=initializer_range, pad_token_id=pad_token_id
            )
        }
    return GraniteModel.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        enable_weight_tying=tie_word_embeddings,
        tok_embeddings=GraniteEmbedding.Config(
            multiplier=embedding_multiplier,
            num_embeddings=vocab_size,
            embedding_dim=dim,
            padding_idx=pad_token_id,
            param_init=embedding_init,
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=norm(),
        lm_head=GraniteLMHead.Config(
            logits_scaling=logits_scaling,
            in_features=dim,
            out_features=vocab_size,
            param_init=linear_init,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=[block] * n_layers,
    )


# Released sizes: every setting is read from the checkpoint's config.json.
MODEL_FLAVORS = ("4.2-3B", "4.2-8B", "4.2-30B")


def load_hf_config(flavor: str, hf_assets_path: str | None) -> dict[str, Any]:
    """The checkpoint's config.json."""
    if hf_assets_path is None:
        raise ValueError(
            f"Granite {flavor} reads its settings from config.json: pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        return json.load(f)


def _spec_from_hf(hf: dict[str, Any]) -> dict[str, Any]:
    """make_model_config arguments from a HF config.json."""
    # Transformers 5 saves ``rope_parameters``; older files have ``rope_theta``.
    rope = hf.get("rope_parameters") or {
        "rope_theta": hf["rope_theta"],
        **(hf.get("rope_scaling") or {}),
    }
    # Options transformers implements that no released Granite uses.
    unsupported: dict[str, Any] = {
        "model_type": hf["model_type"] != "granite",
        "hidden_act": hf["hidden_act"] != "silu",
        "attention_bias": hf.get("attention_bias", False),
        "mlp_bias": hf.get("mlp_bias", False),
        "attention_dropout": hf.get("attention_dropout", 0.0) != 0.0,
        "rope_type": rope.get("rope_type", "default") != "default",
    }
    if any(unsupported.values()):
        names = [k for k, bad in unsupported.items() if bad]
        raise NotImplementedError(f"Unsupported Granite config.json settings: {names}")
    return dict(
        dim=hf["hidden_size"],
        n_layers=hf["num_hidden_layers"],
        n_heads=hf["num_attention_heads"],
        n_kv_heads=hf["num_key_value_heads"],
        head_dim=hf.get("head_dim"),
        hidden_dim=hf["intermediate_size"],
        vocab_size=hf["vocab_size"],
        theta=rope["rope_theta"],
        norm_eps=hf["rms_norm_eps"],
        attention_multiplier=hf["attention_multiplier"],
        embedding_multiplier=hf["embedding_multiplier"],
        residual_multiplier=hf["residual_multiplier"],
        logits_scaling=hf["logits_scaling"],
        initializer_range=hf["initializer_range"],
        pad_token_id=hf.get("pad_token_id"),
        tie_word_embeddings=hf["tie_word_embeddings"],
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "varlen",
    hf_assets_path: str | None = None,
) -> GraniteModel.Config:
    """Settings come from ``hf_assets_path``/config.json."""
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"Unknown Granite flavor {flavor}: {MODEL_FLAVORS}")
    hf = load_hf_config(flavor, hf_assets_path)
    max_context_len = hf["max_position_embeddings"]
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
        **_spec_from_hf(hf),
    )
