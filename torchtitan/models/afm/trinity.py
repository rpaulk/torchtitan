# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Arcee Trinity (AFMoE), as transformers' ``AfmoeForCausalLM``.

- Each block normalizes before and after attention, and before and after the
  feed-forward; the first ``num_dense_layers`` blocks are dense SwiGLU, the
  rest MoE with a shared expert.
- Attention output is gated by ``sigmoid(gate_proj(x))`` before ``o_proj``; Q and K
  are RMS-normalized per head.
- Sliding-window layers use RoPE; full-attention layers use none.
- The router scores experts with a sigmoid, picks the top k of score plus
  ``expert_bias``, renormalizes the unbiased scores and multiplies by
  ``route_scale``.
- Experts compute in the activations' dtype, as in HF.
- With muP, embeddings are multiplied by ``sqrt(dim)``.

A variant of the AFM decoder (same vendor, same RoPE). Settings are read from the
checkpoint's config.json. ``6B`` is Trinity Nano, ``26B`` Trinity Mini and ``398B``
Trinity Large; Base, Preview and Thinking checkpoints of a size share its flavor.
The released weights are under OpenMDW-1.1.
"""

from __future__ import annotations

import dataclasses
import json

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common import (
    ColumnParallelLinear,
    Linear,
    VocabParallelEmbedding,
)
from torchtitan.models.common.activation import Sigmoid
from torchtitan.models.common.attention import (
    FlexAttentionMetadata,
    GQAttention,
    SlidingWindowFlexInnerAttention,
    SlidingWindowVarlenInnerAttention,
    VarlenAttentionMetadata,
    VarlenInnerAttention,
)
from torchtitan.models.common.config_utils import (
    get_attention_config,
    make_ffn_config,
    make_gqa_config,
    make_shared_expert_ffn_config,
)
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.decoder_sharding import (
    colwise_sharding_config,
    lm_head_sharding_config,
    norm_sharding_config,
    residual_activation_placement,
    token_embedding_sharding_config,
)
from torchtitan.models.common.hf_dtype_moe import make_hf_dtype_moe_config
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.nn_modules import RMSNorm
from .model import AFMRoPE
from .trinity_state_dict_adapter import AFMoEStateDictAdapter

__all__ = [
    "AFMoEModel",
    "MODEL_FLAVORS",
    "build_model_config",
    "make_model_config",
]

MODEL_FLAVORS = ("6B", "26B", "398B")

SLIDING = "sliding_attention"
FULL = "full_attention"


class AFMoEAttention(GQAttention):
    """``GQAttention`` with a sigmoid gate on the output, before ``wo``."""

    @dataclass(kw_only=True, slots=True)
    class Config(GQAttention.Config):
        gate_proj: Linear.Config

    def __init__(self, config: Config):
        super().__init__(config)
        self.gate_proj = config.gate_proj.build()

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xq_THK, xk_THK, xv_THV = self.qkv_linear(x_TD)
        gate_TD = self.gate_proj(x_TD)

        assert self.q_norm is not None and self.k_norm is not None
        remat.recompute_needs_tensor(xq_THK)
        xq_THK = self.q_norm(xq_THK)
        remat.recompute_needs_tensor(xk_THK)
        xk_THK = self.k_norm(xk_THK)

        if self.rope is not None:
            remat.recompute_needs_tensor(xq_THK, xk_THK)
            xq_THK, xk_THK = self.rope(xq_THK, xk_THK, positions)

        out_THV = remat.region(
            self.inner_attention,
            self.remat_region_name("inner_attention"),
            recompute=self.remat_should_recompute("inner_attention"),
        )(
            xq_THK,
            xk_THK,
            xv_THV,
            attention_metadata=attention_metadata,
            scale=self.scaling,
            enable_gqa=self.enable_gqa,
        )
        remat.recompute_needs_tensor(out_THV, gate_TD)
        out_THV = out_THV.contiguous()
        out_TD = out_THV.view(out_THV.shape[0], -1)
        return self.wo(out_TD * torch.sigmoid(gate_TD))


class AFMoERouterGate(HiMidLoLinear):
    """The router gate in the input's dtype, as HF: a bf16 matmul for bf16 inputs,
    then an fp32 output. ``HiMidLoLinear`` would accumulate in fp32 instead.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(HiMidLoLinear.Config):
        pass

    def _linear(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        return F.linear(input, weight, bias).float()


class AFMoETransformerBlock(TransformerBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        attention_out_norm: RMSNorm.Config
        ffn_out_norm: RMSNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.attention_out_norm = config.attention_out_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.ffn_out_norm = config.ffn_out_norm.build()

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ):
        attn_out = self.attention(self.attention_norm(x), attention_metadata, positions)
        attn_out = self.attention_out_norm(attn_out)
        remat.recompute_needs_tensor(attn_out)
        h = x + attn_out

        remat.recompute_needs_tensor(h)
        ffn_input = self.ffn_norm(h)
        if isinstance(self.feed_forward, MoE):
            ffn_out = self.feed_forward(
                ffn_input,
                padding_mask_T=padding_mask,
                aux_loss_denominator=aux_loss_denominator,
            )
        else:
            ffn_out = self.feed_forward(ffn_input)
        ffn_out = self.ffn_out_norm(ffn_out)
        remat.recompute_needs_tensor(ffn_out)
        return h + ffn_out


class AFMoEModel(Decoder):
    state_dict_adapter_cls = AFMoEStateDictAdapter

    @classmethod
    def _register_optimizer_hooks(
        cls, optimizers, model_parts, parallelism_context
    ) -> None:
        from torchtitan.models.common.moe import register_moe_load_balancing_hook

        register_moe_load_balancing_hook(optimizers, model_parts, parallelism_context)

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        dim: int = 2048
        vocab_size: int = 200192
        embed_scale: float = 1.0
        """muP input scale, ``sqrt(dim)`` in the released checkpoints."""
        # Compiled bf16 math can round differently from HF's, so only the loss.
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(regions=["loss"])
        )

    def __init__(self, config: Config):
        super().__init__(config)
        self.embed_scale = config.embed_scale

    def forward_embeddings(
        self,
        h: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata=None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ):
        """``h`` is the unscaled token embedding (first pipeline stage only is scaled)."""
        if self.tok_embeddings is not None:
            h = h * self.embed_scale
        return super().forward_embeddings(
            h,
            positions,
            attention_metadata,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
        )


def _fields(config: Any) -> dict[str, Any]:
    return {
        f.name: getattr(config, f.name) for f in dataclasses.fields(config) if f.init
    }


def _rope_theta(hf: dict[str, Any]) -> float:
    """Released files have ``rope_theta``; transformers 5 saves ``rope_parameters``."""
    rope = hf.get("rope_scaling") or hf.get("rope_parameters") or {}
    rope_type = rope.get("rope_type", rope.get("type", "default"))
    if rope_type != "default":
        raise NotImplementedError(f"AFMoE rope_type {rope_type!r}")
    # pyrefly: ignore [bad-return]
    return rope.get("rope_theta", hf.get("rope_theta", 10000.0))


def _check_supported(hf: dict[str, Any]) -> None:
    """Reject config.json settings this port would otherwise silently ignore."""
    if hf["model_type"] != "afmoe":
        raise ValueError(f"Not an afmoe config: {hf['model_type']!r}")
    unsupported: dict[str, Any] = {
        "attention_bias": hf.get("attention_bias", False),
        "attention_dropout": hf.get("attention_dropout", 0.0),
        "hidden_act": hf.get("hidden_act", "silu") != "silu",
        "score_func": hf.get("score_func", "sigmoid") != "sigmoid",
        "route_norm": not hf.get("route_norm", True),
        "num_shared_experts": hf["num_shared_experts"] < 1,
    }
    if bad := [name for name, value in unsupported.items() if value]:
        raise NotImplementedError(f"Unsupported AFMoE config settings: {bad}")


def make_model_config(
    hf: dict[str, Any],
    attn_backend: str = "flex",
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> AFMoEModel.Config:
    """Build the model config from the contents of a HF AFMoE config.json."""
    _check_supported(hf)
    dim = hf["hidden_size"]
    n_heads = hf["num_attention_heads"]
    n_kv_heads = hf.get("num_key_value_heads") or n_heads
    head_dim = hf.get("head_dim") or dim // n_heads
    vocab_size = hf["vocab_size"]
    n_layers = hf["num_hidden_layers"]
    num_experts = hf["num_experts"]
    top_k = hf["num_experts_per_tok"]
    moe_hidden_dim = hf["moe_intermediate_size"]
    layer_types = hf.get("layer_types") or [
        SLIDING if (i + 1) % hf["global_attn_every_n_layers"] else FULL
        for i in range(n_layers)
    ]

    normal_init = partial(nn.init.normal_, std=hf["initializer_range"])
    init: dict[str, Callable] = {"weight": normal_init}
    enable_sp = parallelism.enable_sequence_parallel
    if parallelism.expert_parallel_degree > 1:
        raise ValueError("Trinity does not support expert parallelism.")
    layout = residual_activation_placement(enable_sp=enable_sp)

    def norm_config(size: int) -> RMSNorm.Config:
        return RMSNorm.Config(
            normalized_shape=size,
            eps=hf["rms_norm_eps"],
            param_init={"weight": nn.init.ones_},
            sharding_config=norm_sharding_config(enable_sp=enable_sp),
        )

    norm = norm_config(dim)
    full = get_attention_config(attn_backend)
    if isinstance(full, VarlenInnerAttention.Config):
        sliding = SlidingWindowVarlenInnerAttention.Config(
            sliding_window_size=hf["sliding_window"]
        )
    else:
        sliding = SlidingWindowFlexInnerAttention.Config(
            sliding_window_size=hf["sliding_window"],
            # pyrefly: ignore [missing-attribute]
            block_size=full.block_size,
            # pyrefly: ignore [missing-attribute]
            kernel_options=full.kernel_options,
        )
    rope = AFMRoPE.Config(
        dim=head_dim, max_context_length=seq_len, theta=_rope_theta(hf)
    )

    def attention(kind: str) -> AFMoEAttention.Config:
        base = make_gqa_config(
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            wqkv_param_init=init,
            wo_param_init=init,
            qk_norm=norm_config(head_dim),
            inner_attention={FULL: full, SLIDING: sliding}[kind],
            rope=rope if kind == SLIDING else None,
            enable_sp=enable_sp,
        )
        return AFMoEAttention.Config(
            **_fields(base),
            gate_proj=ColumnParallelLinear.Config(
                in_features=dim,
                out_features=n_heads * head_dim,
                param_init=init,
                sharding_config=colwise_sharding_config(input_layout=layout),
            ),
        )

    def moe() -> MoE.Config:
        config = make_hf_dtype_moe_config(
            dim=dim,
            hidden_dim=moe_hidden_dim,
            num_experts=num_experts,
            top_k=top_k,
            score_func=Sigmoid.Config(),
            route_norm=True,
            route_scale=hf["route_scale"],
            initializer_range=hf["initializer_range"],
            enable_sp=enable_sp,
            expert_bias=True,
        )
        gate = _fields(config.router.gate) | {"param_init": {"weight": nn.init.zeros_}}
        return dataclasses.replace(
            config,
            router=dataclasses.replace(
                config.router, gate=AFMoERouterGate.Config(**gate)
            ),
            shared_experts=make_shared_expert_ffn_config(
                dim=dim,
                hidden_dim=moe_hidden_dim * hf["num_shared_experts"],
                w13_param_init=init,
                w2_param_init=init,
                enable_sp=enable_sp,
            ),
            load_balance_coeff=hf["load_balance_coeff"],
            # Unlike the other users of this MoE, the bias is load-balanced.
            freeze_expert_bias=False,
        )

    layers = [
        AFMoETransformerBlock.Config(
            attention=attention(kind),
            attention_norm=norm,
            attention_out_norm=norm,
            ffn_norm=norm,
            ffn_out_norm=norm,
            feed_forward=(
                make_ffn_config(
                    dim=dim,
                    hidden_dim=hf["intermediate_size"],
                    w13_param_init=init,
                    w2_param_init=init,
                    enable_sp=enable_sp,
                )
                if i < hf["num_dense_layers"]
                else moe()
            ),
        )
        for i, kind in zip(range(n_layers), layer_types, strict=True)
    ]
    return AFMoEModel.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        embed_scale=dim**0.5 if hf.get("mup_enabled") else 1.0,
        enable_weight_tying=hf.get("tie_word_embeddings", False),
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            padding_idx=hf.get("pad_token_id"),
            param_init=init,
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=norm,
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=init,
            sharding_config=lm_head_sharding_config(),
        ),
        # pyrefly: ignore [bad-argument-type]
        layers=layers,
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> AFMoEModel.Config:
    """Build ``flavor`` from ``hf_assets_path``/config.json.

    ``seq_len`` defaults to ``max_position_embeddings``.
    """
    if flavor not in MODEL_FLAVORS:
        raise KeyError(flavor)
    if hf_assets_path is None:
        raise ValueError(
            f"AFMoE {flavor} reads its settings from config.json: pass hf_assets_path"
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
