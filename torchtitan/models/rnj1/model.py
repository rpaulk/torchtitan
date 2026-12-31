# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Rnj-1: the Gemma 3 text decoder, plus Rnj-1.5's block-local attention.

References: ``transformers.models.gemma3.modeling_gemma3`` (Gemma3Text*) for every
module, and vLLM's ``model_executor/models/rnj1.py`` for ``chunked_attention``,
which transformers' Gemma 3 does not implement: positions are cut into blocks of
``sliding_window // 2`` tokens, and a query sees its own block (causally) and the
block before it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn.attention.flex_attention import and_masks

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan.models.common.attention import (
    create_attention_mask,
    FlexAttentionMetadata,
    FlexInnerAttention,
    get_causal_mask_mod,
    get_efficient_causal_mask_mod_for_packed_document,
)
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.rope import CosSinRoPE
from torchtitan.models.gemma4.model import Gemma4RoPE

from .state_dict_adapter import Rnj1StateDictAdapter


class Gemma3RMSNorm(RMSNorm):
    """HF Gemma3RMSNorm: the weight is stored as an offset from one.

    ``x_hat * (1 + weight)``, computed in fp32 and cast back. Storing ``1 + weight``
    instead would round the offsets away in bf16.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = input.float()
        # pyrefly: ignore [unsupported-operation]
        out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        assert self.weight is not None
        return (out * (1.0 + self.weight.float())).type_as(input)


class Rnj1RoPE(CosSinRoPE):
    """HF Gemma 3 RoPE: YaRN's magnitude factor is applied to cos and sin, and
    q and k are rotated in their own dtype."""

    @dataclass(kw_only=True, slots=True)
    class Config(CosSinRoPE.Config):
        magnitude: float = 1.0
        """HF ``attention_scaling``: multiplies cos and sin."""

    apply_rotary_emb = staticmethod(Gemma4RoPE.apply_rotary_emb)

    def _precompute_cache(self) -> torch.Tensor:
        cfg = self.config
        # On the CPU, as HF computes it when loading: the GPU's pow rounds
        # differently, and the difference grows with the position.
        with torch.device("cpu"):
            inv_freq_F = cfg.inv_freq()
        positions_P = torch.arange(cfg.max_context_length, dtype=torch.float32)
        angles_PF = torch.outer(positions_P, inv_freq_F.to(positions_P.device))
        angles_PD = torch.cat([angles_PF, angles_PF], dim=-1)
        cache = torch.cat([angles_PD.cos(), angles_PD.sin()], dim=-1)
        # pyrefly: ignore [missing-attribute]
        return cache * cfg.magnitude


def get_chunk_mask_mod(positions: torch.Tensor, chunk_size: int):
    """A key is visible if its block is the query's block or the one before it.

    Blocks are aligned to each document's start, so this takes the per-document
    positions. Causality and document boundaries are separate masks.
    """
    block = positions // chunk_size

    def chunk_mask(b, h, q_idx, kv_idx):
        return block[q_idx] - block[kv_idx] <= 1

    return chunk_mask


class ChunkedFlexInnerAttention(FlexInnerAttention):
    """FlexAttention with Rnj-1.5's causal block-local mask.

    A class of its own, so the decoder builds its mask next to the full-attention
    one of the global layers.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(FlexInnerAttention.Config):
        chunk_size: int

        @property
        def is_full_attention(self) -> bool:
            return False

        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> FlexAttentionMetadata:
            del padding_mask, max_num_documents, max_context_length
            seq_len = positions.shape[0]
            return create_attention_mask(
                and_masks(
                    get_causal_mask_mod(),
                    get_efficient_causal_mask_mod_for_packed_document(positions),
                    get_chunk_mask_mod(positions, self.chunk_size),
                ),
                1,
                None,
                seq_len,
                seq_len,
                device=positions.device,
                BLOCK_SIZE=self.block_size,
                separate_full_blocks=not is_in_batch_invariant_mode(),
            )


class Rnj1TransformerBlock(TransformerBlock):
    """HF Gemma3DecoderLayer: a norm before and after attention and the MLP."""

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        post_attention_norm: RMSNorm.Config
        post_ffn_norm: RMSNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.post_attention_norm = config.post_attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.post_ffn_norm = config.post_ffn_norm.build()

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | None,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del padding_mask, aux_loss_denominator
        attn = self.attention(self.attention_norm(x), attention_metadata, positions)
        h = x + self.post_attention_norm(attn)
        return h + self.post_ffn_norm(self.feed_forward(self.ffn_norm(h)))


class Rnj1Model(Decoder):
    """``Gemma3ForCausalLM`` text model: embeddings times sqrt(dim), tied lm_head
    and soft-capped logits (in ``lm_head``)."""

    state_dict_adapter_cls = Rnj1StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        pass

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata=None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ):
        h = tokens
        if self.tok_embeddings is not None:
            h = self.tok_embeddings(tokens)
            # HF casts the scale to the weight dtype before multiplying.
            h = h * torch.full(
                (), self.config.dim**0.5, dtype=h.dtype, device=h.device
            )
        return self.forward_embeddings(
            h,
            positions,
            attention_metadata,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
        )
