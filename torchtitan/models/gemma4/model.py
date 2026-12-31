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

from dataclasses import dataclass
from typing import Any

import spmd_types as spmd
import torch
import torch.nn.functional as F
import torch_remat as remat
from torch.export import register_dataclass

from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import (
    invariant_to_replicate,
    spmd_dense_sp_enabled,
    spmd_mesh_group,
)
from torchtitan.models.base.module import Module
from torchtitan.models.common.activation import BinaryActivationFn
from torchtitan.models.common.attention import Attention, GQAttention, InnerAttention
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.decoder_sharding import attention_activation_placement
from torchtitan.models.common.linear import ColumnParallelLinear, Linear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.rope import CosSinRoPE

from .ple import Gemma4LayerPLE, Gemma4PerLayerEmbedding
from .sharding import invariant_kv_activation_placement
from .state_dict_adapter import Gemma4StateDictAdapter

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


class Gemma4GateUpLinear(ColumnParallelLinear):
    """DenseFeedForward ``w13`` computed as HF's separate gate and up matmuls.

    The weight stays one ``[2, F, D]`` parameter. One ``[2F, D]`` matmul can select
    another GPU bf16 kernel than two ``[F, D]`` ones and round differently.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(ColumnParallelLinear.Config):
        num_linears: int = 2
        inplace_wgrad_accum: bool = False
        """The in-place WGRAD path computes one fused matmul, so it must be off."""

        def __post_init__(self) -> None:
            if self.num_linears != 2 or self.bias or self.inplace_wgrad_accum:
                raise ValueError(
                    "Gemma4GateUpLinear needs num_linears=2, no bias and "
                    "inplace_wgrad_accum=False"
                )

    def _linear(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        del bias
        # unbind, not two indexings: one stacked [2, F, D] gradient in backward.
        gate, up = weight.unbind(0)
        return torch.cat([F.linear(input, gate), F.linear(input, up)], dim=-1)


class Gemma4QKVLinear(Module):
    """Separate q, optional k, optional v projections, split into heads ``[T, H, head_dim]``.

    Under TP each projection shards its heads, except that ``replicate_kv`` keeps
    K/V whole and TP-Invariant (the attention converts them to Replicate).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        head_dim: int
        replicate_kv: bool = False
        wq: Linear.Config
        wk: Linear.Config | None = None
        wv: Linear.Config | None = None

    def __init__(self, config: Config):
        super().__init__()
        self.head_dim = config.head_dim
        self.replicate_kv = config.replicate_kv
        self.wq = config.wq.build()
        self.wk = config.wk.build() if config.wk is not None else None
        self.wv = config.wv.build() if config.wv is not None else None

    def _heads(self, x_TR: torch.Tensor, *, replicated: bool) -> torch.Tensor:
        # Type checking cannot express a view that splits the TP-sharded dim.
        with spmd.local():
            x_THK = x_TR.view(x_TR.shape[0], -1, self.head_dim)
            if spmd.is_type_checking():
                spmd.assert_type(
                    x_THK,
                    invariant_kv_activation_placement()
                    if replicated
                    else attention_activation_placement(),
                )
        return x_THK

    def forward(self, x: torch.Tensor):
        xq = self._heads(self.wq(x), replicated=False)
        tp_group = spmd_mesh_group(MeshAxisName.TP)
        if self.replicate_kv and tp_group is not None and spmd_dense_sp_enabled():
            # The unsharded K/V projections need every token.
            x = spmd.redistribute(
                x,
                tp_group,
                src=spmd.S(0),
                dst=spmd.I,
                backward_options={"op_dtype": x.dtype},
            )
        replicated = self.replicate_kv
        xk = None if self.wk is None else self._heads(self.wk(x), replicated=replicated)
        xv = None if self.wv is None else self._heads(self.wv(x), replicated=replicated)
        return xq, xk, xv


class Gemma4RMSNorm(RMSNorm):
    """HF Gemma4RMSNorm: normalize and scale in fp32, then cast back.

    torch's GPU rms_norm kernel (nn.RMSNorm) rounds a few bf16 values per million differently, and
    Gemma 4's gradients amplify that into a visible gap to HF.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = input.float()
        out = x * torch.pow(x.pow(2).mean(-1, keepdim=True) + self.eps, -0.5)
        if self.weight is not None:
            out = out * self.weight.float()
        return out.type_as(input)


class Gemma4RoPE(CosSinRoPE):
    """Cos/sin RoPE with HF's 'proportional' partial rotation (global layers rotate 25% of the angles).

    Rotates in the query's dtype, as HF does. The shared CosSinRoPE rotates in fp32.
    """

    @staticmethod
    def apply_rotary_emb(
        query: torch.Tensor,
        key: torch.Tensor | None,
        rope_cache: torch.Tensor,
        *,
        inverse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """HF apply_rotary_pos_emb: cast cos/sin to the input dtype, then rotate in it."""
        if inverse:
            raise NotImplementedError("Gemma4RoPE does not support inverse rotation.")
        head_dim = query.shape[-1]
        cos = rope_cache[..., :head_dim].to(query.dtype)
        sin = rope_cache[..., head_dim:].to(query.dtype)

        def rotate(x: torch.Tensor) -> torch.Tensor:
            return x * cos + CosSinRoPE._rotate_half(x) * sin

        if key is None:
            return rotate(query)
        return rotate(query), rotate(key)

    @dataclass(kw_only=True, slots=True)
    class Config(CosSinRoPE.Config):
        partial_rotary_factor: float = 1.0

    def _precompute_cache(self) -> torch.Tensor:
        cfg = self.config
        dim = cfg.dim
        rope_angles = int(cfg.partial_rotary_factor * dim // 2)
        # On the CPU, as HF computes it when loading: the GPU's pow rounds
        # differently, and the difference grows with the position.
        exponents = torch.arange(
            0, 2 * rope_angles, 2, dtype=torch.float32, device="cpu"
        )
        inv_freq = 1.0 / (cfg.theta ** (exponents / dim))
        nope_angles = dim // 2 - rope_angles
        if nope_angles > 0:
            inv_freq = F.pad(inv_freq, (0, nope_angles))
        t = torch.arange(cfg.max_context_length, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq.to(t.device))
        angles = torch.cat([freqs, freqs], dim=-1)
        return torch.cat([angles.cos(), angles.sin()], dim=-1)


@dataclass(frozen=True, slots=True)
class Gemma4DocumentMetadata:
    """Per-token document ids, or None when the batch is a single document."""

    document_ids: torch.Tensor | None


register_dataclass(Gemma4DocumentMetadata)


class Gemma4SDPAInnerAttention(InnerAttention):
    """Document-causal SDPA, optionally windowed: every layer with ``attn_backend="sdpa"``,
    which matches HF's default kernels (parity tests).

    Metadata holds the per-token document id derived from ``positions`` (a document starts where the position
    is 0), identical for every layer, so one metadata object serves sliding and global layers; each layer
    applies its own window. It is not None for a single document either: the decoder would then ask every
    layer's config again, and each call syncs with the GPU. A dense ``[T, T]`` mask (O(T^2) memory) is
    built only for several documents or an active window, so training uses flex.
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
        ) -> Gemma4DocumentMetadata:
            del padding_mask, max_context_length
            positions = positions.reshape(-1)
            doc = torch.cumsum((positions == 0).to(torch.int32), dim=0)
            # A packing pipeline mixes one- and many-document batches, and an
            # accelerator graph needs one input structure: always pass the ids.
            if max_num_documents is not None and max_num_documents > 1:
                return Gemma4DocumentMetadata(doc)
            # Without packing (and in forward(), as in HF) one document gets no ids,
            # which selects is_causal below. Document ids never decrease. Checked here,
            # once per batch, because reading the result syncs with the GPU.
            return Gemma4DocumentMetadata(None if bool(doc[0] == doc[-1]) else doc)

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.sliding_window_size = config.sliding_window_size

    # The document ids come in as metadata, without SPMD types. This kernel runs
    # in the sharding config's local region, which declares the output type.
    @spmd.no_typecheck()
    def forward(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        *,
        attention_metadata: Gemma4DocumentMetadata | None = None,
        scale: float | None = None,
        enable_gqa: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        T = q_THK.shape[0]
        window = self.sliding_window_size
        doc = None if attention_metadata is None else attention_metadata.document_ids
        if doc is not None:
            doc = doc.to(q_THK.device)
        # For one document shorter than the window, HF passes is_causal=True and no mask (its
        # _ignore_causal_mask_sdpa). That can select another GPU kernel than the equivalent mask,
        # which rounds differently.
        plain_causal = (window is None or T < window) and doc is None
        mask = None
        if not plain_causal:
            idx = torch.arange(T, device=q_THK.device)
            mask = idx[:, None] >= idx[None, :]
            if doc is not None:
                mask = mask & (doc[:, None] == doc[None, :])
            if window is not None:
                # HF sliding window: key visible when q_idx - kv_idx < window.
                mask = mask & (idx[:, None] - idx[None, :] < window)
        q = q_THK.transpose(0, 1).unsqueeze(0)
        k = k_THK.transpose(0, 1).unsqueeze(0)
        v = v_THV.transpose(0, 1).unsqueeze(0)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            is_causal=plain_causal and T > 1,
            scale=scale,
            enable_gqa=enable_gqa,
        )
        return out.squeeze(0).transpose(0, 1)


class SharedKVStates:
    """K/V stored for the KV-shared layers, keyed by layer type.

    Deliberately not a dict: FSDP's forward hooks rebuild container arguments,
    so writes into a dict argument would be lost.
    """

    def __init__(self) -> None:
        self.by_layer_type: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}


class Gemma4Attention(Attention):
    """GQA with unit scale, QK norm, scaleless V norm, K-as-V and cross-layer KV sharing."""

    @dataclass(kw_only=True, slots=True)
    class Config(Attention.Config):
        dim: int
        n_kv_heads: int
        head_dim: int
        # Not named qkv_linear: Decoder would require TP to divide n_kv_heads,
        # and Gemma 4 also supports a single, replicated KV head.
        qkv: Gemma4QKVLinear.Config
        wo: Linear.Config
        q_norm: RMSNorm.Config
        k_norm: RMSNorm.Config | None = None
        v_norm: RMSNorm.Config | None = None
        rope: Gemma4RoPE.Config
        layer_type: str = SLIDING
        is_kv_shared_layer: bool = False
        store_full_length_kv: bool = False

        __post_init__ = GQAttention.Config.__post_init__
        flops = GQAttention.Config.flops

    def __init__(self, config: Config):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.scaling = 1.0
        self.layer_type = config.layer_type
        self.is_kv_shared_layer = config.is_kv_shared_layer
        self.store_full_length_kv = config.store_full_length_kv
        self.rope = config.rope.build()
        self.qkv_linear = config.qkv.build()
        self.wo = config.wo.build()
        self.inner_attention = config.inner_attention.build()
        self.q_norm = config.q_norm.build()
        self.k_norm = config.k_norm.build() if config.k_norm is not None else None
        self.v_norm = config.v_norm.build() if config.v_norm is not None else None

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata: Any,
        positions: torch.Tensor | None = None,
        shared_kv_states: SharedKVStates | None = None,
    ) -> torch.Tensor:
        if positions is not None:
            positions = positions.reshape(-1)
        # The projections declare their own remat regions; the norms read them with bare ops.
        xq, xk, xv = self.qkv_linear(x_TD)
        remat.recompute_needs_tensor(xq)
        xq = self.q_norm(xq)
        if self.is_kv_shared_layer:
            assert shared_kv_states is not None, "KV-shared layer needs the stored K/V"
            xk, xv = shared_kv_states.by_layer_type[self.layer_type]
            xq = self.rope(xq, None, positions)
        else:
            if xv is None:  # attention_k_eq_v: V is the raw K projection
                xv = xk
            remat.recompute_needs_tensor(xk, xv)
            xk = self.k_norm(xk)
            if self.v_norm is not None:
                xv = self.v_norm(xv)
            if self.qkv_linear.replicate_kv:
                # Each TP rank attends with other query heads, so the backward
                # has to sum the K/V gradients.
                xk = invariant_to_replicate(xk, MeshAxisName.TP)
                xv = invariant_to_replicate(xv, MeshAxisName.TP)
            xq, xk = self.rope(xq, xk, positions)
            if self.store_full_length_kv and shared_kv_states is not None:
                shared_kv_states.by_layer_type[self.layer_type] = (xk, xv)
        out = remat.region(
            self.inner_attention,
            self.remat_region_name("inner_attention"),
            recompute=self.remat_should_recompute("inner_attention"),
        )(
            xq,
            xk,
            xv,
            attention_metadata=attention_metadata,
            scale=self.scaling,
            enable_gqa=xq.shape[1] != xk.shape[1],
        )
        remat.recompute_needs_tensor(out)
        out = out.contiguous()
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

        def __post_init__(self) -> None:
            norms = (self.post_ffn_norm_1, self.pre_ffn_norm_2, self.post_ffn_norm_2)
            if self.moe is not None and any(n is None for n in norms):
                raise ValueError(
                    "a MoE block needs post_ffn_norm_1, pre_ffn_norm_2 and post_ffn_norm_2"
                )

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
            assert config.post_ffn_norm_1 and config.pre_ffn_norm_2
            assert config.post_ffn_norm_2  # checked in Config.__post_init__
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
        shared_kv_states: SharedKVStates | None = None,
    ) -> torch.Tensor:
        del padding_mask, aux_loss_denominator
        attn = self.attention(
            self.attention_norm(x), attention_metadata, positions, shared_kv_states
        )
        # Sandwich norms read the attention, MLP and MoE outputs with bare ops.
        remat.recompute_needs_tensor(attn)
        h = x + self.post_attention_norm(attn)
        mlp = self.feed_forward(self.ffn_norm(h))
        if self.moe is not None:
            moe = self.moe(self.pre_ffn_norm_2(h), h)
            remat.recompute_needs_tensor(mlp, moe)
            mlp = self.post_ffn_norm_1(mlp) + self.post_ffn_norm_2(moe)
        remat.recompute_needs_tensor(mlp)
        h = h + self.post_ffn_norm(mlp)
        if self.ple is not None and per_layer_input is not None:
            h = self.ple(h, per_layer_input)
        # HF multiplies in place (`hidden_states *= layer_scalar`), so h keeps its dtype.
        return h * self.layer_scalar.to(h.dtype)


class Gemma4LMHead(Linear):
    """lm_head with HF's final logit soft-capping.

    The cap lives here, not in the model forward, because the chunked loss skips
    the model head and calls ``lm_head`` directly.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        softcapping: float | None = None

    def __init__(self, config: Config):
        super().__init__(config)
        self.softcapping = config.softcapping

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        logits = super().forward(input)
        if self.softcapping is None:
            return logits
        return torch.tanh(logits / self.softcapping) * self.softcapping


class Gemma4Model(Decoder):
    """Gemma 4 text decoder (Gemma4ForCausalLM equivalent)."""

    state_dict_adapter_cls = Gemma4StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        ple: Gemma4PerLayerEmbedding.Config | None = None

    def __init__(self, config: Config):
        super().__init__(config)
        self.embed_scale = config.dim**0.5
        self.ple = config.ple.build() if config.ple is not None else None

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: Any = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
        shared_kv_states: SharedKVStates | None = None,
    ):
        tokens_T = self._flatten_tokens(tokens)
        if positions is None:
            positions = torch.arange(tokens_T.shape[0], device=tokens_T.device)
        positions = positions.reshape(-1)
        if attention_metadata is None:
            attention_metadata = self._get_attention_metadata(positions)
        h = self._embed_tokens(tokens_T)
        per_layer_inputs = self.ple(tokens_T, h) if self.ple is not None else None
        return self._decode(
            h,
            per_layer_inputs,
            positions,
            attention_metadata,
            padding_mask=padding_mask,
            batched=tokens.dim() == 2,
            shared_kv_states=shared_kv_states,
        )

    def _flatten_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """``[T]`` from ``[T]`` or ``[1, T]``.

        Attention has no batch dimension: flattening a larger batch would let
        sequences attend to each other.
        """
        if tokens.dim() == 2 and tokens.shape[0] != 1:
            raise ValueError(
                f"Gemma 4 supports batch size 1, got batch size {tokens.shape[0]}; "
                "pack documents into one sequence, restarting positions at 0"
            )
        return tokens.reshape(-1)

    def _embed_tokens(self, tokens_T: torch.Tensor) -> torch.Tensor:
        """Token embeddings times sqrt(dim)."""
        emb = self.tok_embeddings(tokens_T)
        # HF casts the scale to the weight dtype before multiplying.
        # torch.full: torch.tensor copies from the CPU, which graph capture rejects.
        return emb * torch.full(
            (), self.embed_scale, dtype=emb.dtype, device=emb.device
        )

    def _decode(
        self,
        h: torch.Tensor,
        per_layer_inputs: torch.Tensor | None,
        positions: torch.Tensor,
        attention_metadata: Any,
        *,
        padding_mask: torch.Tensor | None,
        batched: bool,
        shared_kv_states: SharedKVStates | None = None,
    ) -> torch.Tensor:
        if shared_kv_states is None:
            shared_kv_states = SharedKVStates()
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
        h = self._pre_lm_head_norm_and_gather(h)
        if self._skip_lm_head:
            return h
        logits = self.lm_head(h)
        return logits.unsqueeze(0) if batched else logits


__all__ = [
    "GeluTanhGLU",
    "Gemma4Attention",
    "Gemma4GateUpLinear",
    "Gemma4Model",
    "Gemma4QKVLinear",
    "Gemma4RMSNorm",
    "Gemma4RoPE",
    "Gemma4SDPAInnerAttention",
    "Gemma4TransformerBlock",
]
