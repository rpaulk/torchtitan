# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mistral 4 flavors.

Released sizes read their settings from the checkpoint's config.json.
"""

import json
import math
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch import nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common import Linear, VocabParallelEmbedding
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.common.decoder_sharding import (
    lm_head_sharding_config,
    norm_sharding_config,
    residual_activation_placement,
    rope_cache_sharding_config,
    stacked_colwise_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.norm import InputDtypeRMSNorm
from torchtitan.models.gemma4.model import Gemma4SDPAInnerAttention
from torchtitan.models.gemma4.moe import Gemma4GroupedLinear
from torchtitan.models.gemma4.sharding import unsharded_state_sharding_config

from .model import (
    Mistral4Attention,
    Mistral4Model,
    Mistral4MoE,
    Mistral4RoPE,
    Mistral4TransformerBlock,
)

__all__ = ["MODEL_FLAVORS", "build_model_config", "make_model_config"]

_NORM_INIT = {"weight": nn.init.ones_}


def _state(*names: str) -> ShardingConfig:
    """Whole on every TP rank (TP is not supported); FSDP shards them."""
    return unsharded_state_sharding_config(*names, enable_sp=False)


def _init_embedding(weight: torch.Tensor, *, std: float, pad_token_id: int) -> None:
    """As HF: std ``initializer_range`` and a zero row for the pad token."""
    nn.init.normal_(weight, std=std)
    with torch.no_grad():
        weight[pad_token_id].zero_()


def _yarn_mscale(factor: float, mscale: float) -> float:
    """transformers ``yarn_get_mscale``."""
    return 1.0 if factor <= 1 else 0.1 * mscale * math.log(factor) + 1.0


def make_model_config(
    hf: dict[str, Any],
    attn_backend: str = "flex",
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
    model_config_cls: type[Mistral4Model.Config] = Mistral4Model.Config,
) -> Mistral4Model.Config:
    """Config from a HF ``Mistral4Config`` dict (``text_config`` of the release)."""
    if hf["hidden_act"] != "silu":
        raise ValueError(f"Mistral 4 supports silu only, got {hf['hidden_act']!r}.")
    if hf["num_key_value_heads"] not in (None, hf["num_attention_heads"]):
        # MLA's kv_b_proj outputs num_attention_heads heads; HF's GQA repeat does
        # not apply to any released size.
        raise ValueError("Mistral 4 needs num_key_value_heads == num_attention_heads.")
    if hf.get("attention_dropout"):
        raise ValueError("Mistral 4 does not support attention dropout.")
    if attn_backend == "flex":
        inner_attention = FlexInnerAttention.Config()
    elif attn_backend == "sdpa":
        # Document-causal SDPA, the kernel HF uses by default. Builds a dense
        # [T, T] mask for packed documents.
        inner_attention = Gemma4SDPAInnerAttention.Config()
    else:
        raise ValueError(
            f"Mistral 4 supports attn_backend 'flex' or 'sdpa', got {attn_backend!r}"
        )

    dim = hf["hidden_size"]
    n_heads = hf["num_attention_heads"]
    nope, rot = hf["qk_nope_head_dim"], hf["qk_rope_head_dim"]
    v_dim, kv_rank = hf["v_head_dim"], hf["kv_lora_rank"]
    q_rank = hf["q_lora_rank"]
    num_experts = hf["n_routed_experts"]
    moe_dim = hf["moe_intermediate_size"]
    std = hf["initializer_range"]
    eps = hf["rms_norm_eps"]
    bias = hf["attention_bias"]
    pad_token_id = hf["pad_token_id"]
    vocab_size = hf["vocab_size"]

    rope_hf = hf["rope_parameters"]
    if rope_hf["rope_type"] != "yarn":
        raise ValueError(f"Mistral 4 needs YaRN RoPE, got {rope_hf['rope_type']!r}.")
    original = rope_hf["original_max_position_embeddings"]
    factor = rope_hf["factor"]
    if factor is None:
        factor = hf["max_position_embeddings"] / original
    mscale, mscale_all = rope_hf.get("mscale"), rope_hf.get("mscale_all_dim")
    attention_factor = rope_hf.get("attention_factor")
    if attention_factor is None:
        attention_factor = (
            _yarn_mscale(factor, mscale) / _yarn_mscale(factor, mscale_all)
            if mscale and mscale_all
            else _yarn_mscale(factor, 1.0)
        )
    scaling = (nope + rot) ** -0.5
    if mscale_all:
        all_dim = _yarn_mscale(factor, mscale_all)
        scaling = scaling * all_dim * all_dim

    linear_init = {"weight": partial(nn.init.normal_, std=std)}
    bias_init = {**linear_init, "bias": nn.init.zeros_}

    def linear(i: int, o: int, *, use_bias: bool = False) -> Linear.Config:
        return Linear.Config(
            in_features=i,
            out_features=o,
            bias=use_bias,
            param_init=bias_init if use_bias else linear_init,
            sharding_config=_state("weight", "bias") if use_bias else _state("weight"),
        )

    def grouped(i: int, o: int, **kw) -> Gemma4GroupedLinear.Config:
        return Gemma4GroupedLinear.Config(
            group_size=num_experts,
            in_features=i,
            out_features=o,
            param_init=linear_init,
            sharding_config=_state("weight"),
            **kw,
        )

    def norm(size: int, *, eps: float = 1e-6) -> InputDtypeRMSNorm.Config:
        return InputDtypeRMSNorm.Config(
            normalized_shape=size,
            eps=eps,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(enable_sp=False),
        )

    def dense_ffn(hidden: int) -> DenseFeedForward.Config:
        x_layout = residual_activation_placement(enable_sp=False)
        return DenseFeedForward.Config(
            w13=Linear.Config(
                in_features=dim,
                out_features=hidden,
                num_linears=2,
                param_init=linear_init,
                sharding_config=stacked_colwise_sharding_config(input_layout=x_layout),
            ),
            w2=linear(hidden, dim),
        )

    rope = Mistral4RoPE.Config(
        dim=rot,
        max_context_length=seq_len,
        theta=rope_hf["rope_theta"],
        factor=factor,
        beta_fast=rope_hf.get("beta_fast") or 32,
        beta_slow=rope_hf.get("beta_slow") or 1,
        original_max_position_embeddings=original,
        attention_factor_scale=attention_factor,
        truncate=rope_hf.get("truncate", True),
        interleave=hf["rope_interleave"],
        sharding_config=rope_cache_sharding_config(),
    )

    layers = []
    for i in range(hf["num_hidden_layers"]):
        # The q_a/kv_a norms use HF's default eps, not rms_norm_eps.
        attention = Mistral4Attention.Config(
            dim=dim,
            n_heads=n_heads,
            qk_nope_head_dim=nope,
            qk_rope_head_dim=rot,
            v_head_dim=v_dim,
            kv_lora_rank=kv_rank,
            wq=None if q_rank else linear(dim, n_heads * (nope + rot)),
            wq_a=linear(dim, q_rank, use_bias=bias) if q_rank else None,
            q_norm=norm(q_rank) if q_rank else None,
            wq_b=linear(q_rank, n_heads * (nope + rot)) if q_rank else None,
            wkv_a=linear(dim, kv_rank + rot, use_bias=bias),
            kv_norm=norm(kv_rank),
            wkv_b=linear(kv_rank, n_heads * (nope + v_dim)),
            wo=linear(n_heads * v_dim, dim, use_bias=bias),
            rope=rope,
            scaling=scaling,
            llama_4_scaling_beta=rope_hf["llama_4_scaling_beta"],
            inner_attention=inner_attention,
        )
        if i < hf["first_k_dense_replace"]:
            feed_forward = dense_ffn(hf["intermediate_size"])
        else:
            feed_forward = Mistral4MoE.Config(
                num_experts=num_experts,
                top_k=hf["num_experts_per_tok"],
                gate=linear(dim, num_experts),
                experts_w13=grouped(dim, moe_dim, num_linears=2),
                experts_w2=grouped(moe_dim, dim),
                shared_experts=dense_ffn(moe_dim * hf["n_shared_experts"]),
                num_groups=hf["n_group"] or 1,
                topk_groups=hf["topk_group"] or 1,
                norm_topk_prob=hf["norm_topk_prob"],
                routed_scaling_factor=hf["routed_scaling_factor"],
            )
        layers.append(
            Mistral4TransformerBlock.Config(
                attention=attention,
                feed_forward=feed_forward,
                attention_norm=norm(dim, eps=eps),
                ffn_norm=norm(dim, eps=eps),
            )
        )

    embedding_init = {
        "weight": partial(_init_embedding, std=std, pad_token_id=pad_token_id)
    }
    return model_config_cls(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        enable_weight_tying=hf["tie_word_embeddings"],
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            padding_idx=pad_token_id,
            param_init=embedding_init,
            sharding_config=token_embedding_sharding_config(enable_sp=False),
        ),
        norm=norm(dim, eps=eps),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            # Tied to the token embedding, it must not undo its init.
            param_init=embedding_init if hf["tie_word_embeddings"] else linear_init,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
    )


# Released sizes: every setting is read from the checkpoint's config.json.
_RELEASED_FLAVORS = ("small4_119b",)
MODEL_FLAVORS = _RELEASED_FLAVORS


def load_hf_config(flavor: str, hf_assets_path: str | None) -> dict[str, Any]:
    """The text model's settings from the checkpoint's config.json."""
    if hf_assets_path is None:
        raise ValueError(
            f"Mistral 4 {flavor} reads its settings from config.json: "
            "pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        config = json.load(f)
    return config.get("text_config", config)


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> Mistral4Model.Config:
    """Settings come from ``hf_assets_path``/config.json."""
    if flavor not in _RELEASED_FLAVORS:
        raise ValueError(f"Unknown Mistral 4 flavor {flavor}: {_RELEASED_FLAVORS}")
    for degree in (
        "tensor_parallel_degree",
        "context_parallel_degree",
        "expert_parallel_degree",
    ):
        if getattr(parallelism, degree) > 1:
            raise ValueError(f"Mistral 4 does not support {degree} > 1.")
    hf = load_hf_config(flavor, hf_assets_path)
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
