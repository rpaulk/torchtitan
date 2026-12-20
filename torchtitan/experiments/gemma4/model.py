# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma 4 text model on the current torchtitan Decoder API.

Reference for every piece: transformers.models.gemma4.modeling_gemma4 (Gemma4Text*). Differences from a
stock torchtitan decoder:
- separate q/k/v projections: KV-shared layers have no k/v, global layers of dense models reuse K as V
  (attention_k_eq_v), and global layers can have a different KV-head count and head_dim (512);
- unit attention scale (QK RMSNorm), scaleless V RMSNorm, proportional partial RoPE on global layers;
- four norms per block (sandwich), optional per-layer embeddings (PLE, E2B/E4B), a per-layer scalar;
- KV sharing: the last `num_kv_shared_layers` layers reuse K/V stored by the last unshared layer of the
  same type;
- embedding scaled by sqrt(dim), tied lm_head, final logit soft-capping.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from torchtitan.models.base.module import Module
from torchtitan.models.common.activation import BinaryActivationFn
from torchtitan.models.common.attention import GQAttention, InnerAttention
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.rope import CosSinRoPE

from .ple import Gemma4LayerPLE, Gemma4PerLayerEmbedding

SLIDING = "sliding"
GLOBAL = "global"


class GeluTanhGLU(BinaryActivationFn):
    """gelu(gate, approximate='tanh') * up (HF hidden_activation 'gelu_pytorch_tanh')."""

    @dataclass(kw_only=True, slots=True)
    class Config(BinaryActivationFn.Config):
        pass

    def __init__(self, config: Config) -> None:
        pass

    def _activation_fn(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return F.gelu(gate, approximate="tanh") * up


class Gemma4QKVLinear(Module):
    """Separate q, optional k, optional v projections, split into heads ``[T, H, head_dim]``."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        head_dim: int
        wq: Linear.Config
        wk: Linear.Config | None = None
        wv: Linear.Config | None = None

    def __init__(self, config: Config):
        super().__init__()
        self.head_dim = config.head_dim
        self.wq = config.wq.build()
        self.wk = config.wk.build() if config.wk is not None else None
        self.wv = config.wv.build() if config.wv is not None else None

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.shape[0], -1, self.head_dim)

    def forward(self, x: torch.Tensor):
        xq = self._heads(self.wq(x))
        xk = self._heads(self.wk(x)) if self.wk is not None else None
        xv = self._heads(self.wv(x)) if self.wv is not None else None
        return xq, xk, xv


class Gemma4RoPE(CosSinRoPE):
    """Cos/sin RoPE with HF's 'proportional' partial rotation (global layers rotate 25% of the angles)."""

    @dataclass(kw_only=True, slots=True)
    class Config(CosSinRoPE.Config):
        partial_rotary_factor: float = 1.0

    def _precompute_cache(self) -> torch.Tensor:
        cfg = self.config
        dim = cfg.dim
        rope_angles = int(cfg.partial_rotary_factor * dim // 2)
        inv_freq = 1.0 / (
            cfg.theta
            ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / dim)
        )
        nope_angles = dim // 2 - rope_angles
        if nope_angles > 0:
            inv_freq = torch.cat(
                [inv_freq, torch.zeros(nope_angles, dtype=torch.float32)]
            )
        t = torch.arange(cfg.max_context_length, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        angles = torch.cat([freqs, freqs], dim=-1)
        return torch.cat([angles.cos(), angles.sin()], dim=-1)


class Gemma4SDPAInnerAttention(InnerAttention):
    """Document-causal SDPA, optionally windowed. Used for global layers (head_dim 512 is beyond the
    flash/flex kernels) and for every layer with ``attn_backend="sdpa"`` (CPU parity tests).

    Metadata is the per-token document id derived from ``positions`` (a document starts where the position
    is 0), identical for every layer, so one metadata object serves sliding and global layers; each layer
    applies its own window. The dense ``[T, T]`` mask costs O(T^2) memory: fine for tests and global
    layers at moderate length; long-context training should use flex/varlen for sliding layers.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        sliding_window_size: int | None = None

        @property
        def is_full_attention(self) -> bool:
            return self.sliding_window_size is None

        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> torch.Tensor:
            del padding_mask, max_num_documents, max_context_length
            positions = positions.reshape(-1)
            return torch.cumsum((positions == 0).to(torch.int32), dim=0)

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.sliding_window_size = config.sliding_window_size

    def forward(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        *,
        attention_metadata: torch.Tensor | None = None,
        scale: float | None = None,
        enable_gqa: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        T = q_THK.shape[0]
        idx = torch.arange(T, device=q_THK.device)
        mask = idx[:, None] >= idx[None, :]
        if attention_metadata is not None:
            doc = attention_metadata.to(q_THK.device)
            mask = mask & (doc[:, None] == doc[None, :])
        if self.sliding_window_size is not None:
            # HF sliding window: key visible when q_idx - kv_idx < window.
            mask = mask & (idx[:, None] - idx[None, :] < self.sliding_window_size)
        q = q_THK.transpose(0, 1).unsqueeze(0)
        k = k_THK.transpose(0, 1).unsqueeze(0)
        v = v_THV.transpose(0, 1).unsqueeze(0)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, scale=scale, enable_gqa=enable_gqa
        )
        return out.squeeze(0).transpose(0, 1)


class Gemma4Attention(GQAttention):
    """GQA with unit scale, QK norm, scaleless V norm, K-as-V and cross-layer KV sharing."""

    @dataclass(kw_only=True, slots=True)
    class Config(GQAttention.Config):
        v_norm: RMSNorm.Config | None = None
        layer_type: str = SLIDING
        is_kv_shared_layer: bool = False
        store_full_length_kv: bool = False

    def __init__(self, config: Config):
        super().__init__(config)
        self.scaling = 1.0
        self.layer_type = config.layer_type
        self.is_kv_shared_layer = config.is_kv_shared_layer
        self.store_full_length_kv = config.store_full_length_kv
        self.v_norm = config.v_norm.build() if config.v_norm is not None else None
        if self.is_kv_shared_layer:
            self.k_norm = None  # HF has no k_norm on KV-shared layers

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata: Any,
        positions: torch.Tensor | None = None,
        shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        if positions is not None:
            positions = positions.reshape(-1)
        xq, xk, xv = self.qkv_linear(x_TD)
        xq = self.q_norm(xq)
        if self.is_kv_shared_layer:
            assert shared_kv_states is not None, "KV-shared layer needs the stored K/V"
            xk, xv = shared_kv_states[self.layer_type]
            xq = self.rope(xq, None, positions)
        else:
            if xv is None:  # attention_k_eq_v: V is the raw K projection
                xv = xk
            xk = self.k_norm(xk)
            xq, xk = self.rope(xq, xk, positions)
            if self.v_norm is not None:
                xv = self.v_norm(xv)
            if self.store_full_length_kv and shared_kv_states is not None:
                shared_kv_states[self.layer_type] = (xk, xv)
        out = self.inner_attention(
            xq,
            xk,
            xv,
            attention_metadata=attention_metadata,
            scale=self.scaling,
            enable_gqa=xq.shape[1] != xk.shape[1],
        ).contiguous()
        return self.wo(out.view(out.shape[0], -1))


class Gemma4TransformerBlock(TransformerBlock):
    """HF Gemma4TextDecoderLayer: sandwich norms, optional MoE branch, optional PLE, layer scalar."""

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        post_attention_norm: RMSNorm.Config
        post_ffn_norm: RMSNorm.Config
        # MoE branch (26B-A4B): moe(pre_ffn_norm_2(residual)) next to the dense MLP.
        moe: Module.Config | None = None
        post_ffn_norm_1: RMSNorm.Config | None = None
        pre_ffn_norm_2: RMSNorm.Config | None = None
        post_ffn_norm_2: RMSNorm.Config | None = None
        ple: Gemma4LayerPLE.Config | None = None

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.post_attention_norm = config.post_attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.post_ffn_norm = config.post_ffn_norm.build()
        self.moe = config.moe.build() if config.moe is not None else None
        if self.moe is not None:
            assert (
                config.post_ffn_norm_1
                and config.pre_ffn_norm_2
                and config.post_ffn_norm_2
            )
            self.post_ffn_norm_1 = config.post_ffn_norm_1.build()
            self.pre_ffn_norm_2 = config.pre_ffn_norm_2.build()
            self.post_ffn_norm_2 = config.post_ffn_norm_2.build()
        self.ple = config.ple.build() if config.ple is not None else None
        self.register_buffer("layer_scalar", torch.ones(1))

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        self.layer_scalar.fill_(1.0)

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata: Any,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
        per_layer_input: torch.Tensor | None = None,
        shared_kv_states: dict | None = None,
    ) -> torch.Tensor:
        del padding_mask, aux_loss_denominator
        attn = self.attention(
            self.attention_norm(x), attention_metadata, positions, shared_kv_states
        )
        h = x + self.post_attention_norm(attn)
        mlp = self.feed_forward(self.ffn_norm(h))
        if self.moe is not None:
            mlp = self.post_ffn_norm_1(mlp) + self.post_ffn_norm_2(
                self.moe(self.pre_ffn_norm_2(h), h)
            )
        h = h + self.post_ffn_norm(mlp)
        if self.ple is not None and per_layer_input is not None:
            h = self.ple(h, per_layer_input)
        # HF multiplies in place (`hidden_states *= layer_scalar`), so h keeps its dtype.
        return h * self.layer_scalar.to(h.dtype)


class Gemma4Model(Decoder):
    """Gemma 4 text decoder (Gemma4ForCausalLM equivalent)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        ple: Gemma4PerLayerEmbedding.Config | None = None
        final_logit_softcapping: float | None = None

    def __init__(self, config: Config):
        super().__init__(config)
        self.embed_scale = config.dim**0.5
        self.ple = config.ple.build() if config.ple is not None else None
        self.final_logit_softcapping = config.final_logit_softcapping

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: Any = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ):
        tokens_T = tokens.reshape(-1)
        if positions is None:
            positions = torch.arange(tokens_T.shape[0], device=tokens_T.device)
        positions = positions.reshape(-1)
        if attention_metadata is None:
            attention_metadata = self._get_attention_metadata(positions)
        emb = self.tok_embeddings(tokens_T)
        # HF casts the scale to the weight dtype before multiplying.
        h = emb * torch.tensor(self.embed_scale, dtype=emb.dtype, device=emb.device)
        per_layer_inputs = self.ple(tokens_T, h) if self.ple is not None else None

        shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for i, layer in enumerate(self.layers.values()):
            h = layer(
                h,
                attention_metadata.get(type(layer.attention.inner_attention)),
                positions,
                padding_mask=padding_mask,
                per_layer_input=(
                    None if per_layer_inputs is None else per_layer_inputs[:, i, :]
                ),
                shared_kv_states=shared_kv_states,
            )
        h = self.norm(h)
        if self._skip_lm_head:
            return h
        logits = self.lm_head(h)
        if self.final_logit_softcapping is not None:
            cap = self.final_logit_softcapping
            logits = torch.tanh(logits / cap) * cap
        return logits.unsqueeze(0) if tokens.dim() == 2 else logits


def head_dim_for(config: Gemma4Attention.Config) -> int:
    return config.head_dim or config.dim // config.n_heads


__all__ = [
    "GeluTanhGLU",
    "Gemma4Attention",
    "Gemma4Model",
    "Gemma4QKVLinear",
    "Gemma4RoPE",
    "Gemma4SDPAInnerAttention",
    "Gemma4TransformerBlock",
    "math",
]
