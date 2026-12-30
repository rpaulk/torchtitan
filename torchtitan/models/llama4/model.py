# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Llama 4 (Scout, Maverick), as transformers' ``Llama4ForConditionalGeneration``.

- Layers marked 1 in ``no_rope_layers`` (three in four) rotate with Llama 3-scaled
  RoPE (Scout) and, with ``use_qk_norm`` (Scout), then L2-normalize q and k with a
  weightless RMS norm. Their attention is causal within chunks of
  ``attention_chunk_size`` tokens.
- The other layers use no positional encoding, attend causally over the whole
  document, and scale q by a position-dependent temperature.
- The router picks one expert by its logit; the token is multiplied by the
  sigmoid of that logit *before* the expert. A shared expert is added.

Positions, chunks and temperatures are counted within each packed document.
"""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
import torch_remat as remat

from torch.nn.attention.flex_attention import and_masks

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.attention import (
    FlexInnerAttention,
    GQAttention,
    VarlenInnerAttention,
)
from torchtitan.models.common.attention.attention import (
    _needs_dq_write_order,
    create_attention_mask,
    get_causal_mask_mod,
    get_efficient_causal_mask_mod_for_packed_document,
)
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear import maybe_gather_tp_input
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.multimodal import (
    MultimodalModel,
    replicate_to_residual,
)

from .state_dict_adapter import (
    Llama4MultimodalStateDictAdapter,
    Llama4StateDictAdapter,
)
from .vision import Llama4VisionEncoder


def _chunk_mask_mod(positions: torch.Tensor, chunk_size: int):
    chunk_ids = positions // chunk_size

    def chunk_mask(b, h, q_idx, kv_idx):
        return chunk_ids[q_idx] == chunk_ids[kv_idx]

    return chunk_mask


class ChunkedFlexInnerAttention(FlexInnerAttention):
    """Causal attention within fixed chunks of each document."""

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
        ):
            del padding_mask, max_num_documents, max_context_length
            seq_len = positions.shape[0]
            return create_attention_mask(
                and_masks(
                    get_causal_mask_mod(),
                    get_efficient_causal_mask_mod_for_packed_document(positions),
                    _chunk_mask_mod(positions, self.chunk_size),
                ),
                1,
                None,
                seq_len,
                seq_len,
                device=positions.device,
                BLOCK_SIZE=self.block_size,
                separate_full_blocks=not is_in_batch_invariant_mode(),
                compute_dq_write_order=_needs_dq_write_order(self.kernel_options),
            )


class ChunkedVarlenInnerAttention(VarlenInnerAttention):
    """Varlen attention with each chunk of a document as its own sequence."""

    @dataclass(kw_only=True, slots=True)
    class Config(VarlenInnerAttention.Config):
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
        ):
            if max_num_documents is not None:
                max_num_documents += positions.shape[0] // self.chunk_size
                assert max_context_length is not None
                max_context_length = min(max_context_length, self.chunk_size)
            return VarlenInnerAttention.Config.build_attention_metadata(
                self,
                positions % self.chunk_size,
                padding_mask=padding_mask,
                max_num_documents=max_num_documents,
                max_context_length=max_context_length,
            )


class Llama4Attention(GQAttention):
    """RoPE then weightless QK norm, or temperature-scaled q without RoPE."""

    @dataclass(kw_only=True, slots=True)
    class Config(GQAttention.Config):
        qk_norm_eps: float | None = None
        """Epsilon of the weightless QK norm after RoPE; None disables it."""
        attn_temperature_tuning: bool = True
        floor_scale: int = 8192
        attn_scale: float = 0.1

        def flops(self, positions: torch.Tensor) -> int:
            inner = self.inner_attention
            if isinstance(
                inner,
                (ChunkedFlexInnerAttention.Config, ChunkedVarlenInnerAttention.Config),
            ):
                positions = positions % inner.chunk_size
            return GQAttention.Config.flops(self, positions)

    def __init__(self, config: Config):
        super().__init__(config)
        self.qk_norm_eps = config.qk_norm_eps
        self.attn_temperature_tuning = config.attn_temperature_tuning
        self.floor_scale = config.floor_scale
        self.attn_scale = config.attn_scale

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xq_THK, xk_THK, xv_THV = self.qkv_linear(x_TD)
        if self.rope is not None:
            remat.recompute_needs_tensor(xq_THK, xk_THK)
            xq_THK, xk_THK = self.rope(xq_THK, xk_THK, positions)
            if self.qk_norm_eps is not None:
                shape = (xq_THK.shape[-1],)
                remat.recompute_needs_tensor(xq_THK, xk_THK)
                xq_THK = F.rms_norm(xq_THK, shape, eps=self.qk_norm_eps)
                xk_THK = F.rms_norm(xk_THK, shape, eps=self.qk_norm_eps)
        elif self.attn_temperature_tuning:
            if positions is None:
                positions = torch.arange(xq_THK.shape[0], device=xq_THK.device)
            scales_T = (
                torch.log1p(torch.floor((positions.float() + 1.0) / self.floor_scale))
                * self.attn_scale
                + 1.0
            )
            remat.recompute_needs_tensor(xq_THK)
            xq_THK = (xq_THK * scales_T[:, None, None]).to(xq_THK.dtype)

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
        remat.recompute_needs_tensor(out_THV)
        out_THV = out_THV.contiguous()
        return self.wo(out_THV.view(out_THV.shape[0], -1))


class Llama4MoE(MoE):
    """Top-1 ``MoE`` whose router score scales the expert's input, not its output."""

    @dataclass(kw_only=True, slots=True)
    class Config(MoE.Config):
        def __post_init__(self) -> None:
            MoE.Config.__post_init__(self)
            if self.router.top_k != 1:
                raise ValueError("Llama 4 MoE routes each token to one expert")

    def forward(
        self,
        x_TD: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> torch.Tensor:
        routed_x_TD, routed_mask_T = self._maybe_shard_routed_branch_inputs_across_tp(
            x_TD, padding_mask_T
        )
        scores_T1, expert_ids_T1, routing_map_TE = self.router(
            routed_x_TD,
            self.expert_bias_E,
            padding_mask_T=routed_mask_T,
            aux_loss_denominator=aux_loss_denominator,
        )
        remat.recompute_needs_tensor(routed_x_TD, scores_T1)
        scaled_x_TD = (routed_x_TD * scores_T1).to(routed_x_TD.dtype)
        out_TD = self.routed_experts(
            scaled_x_TD, torch.ones_like(scores_T1), expert_ids_T1, routing_map_TE
        )
        return self._add_shared_experts_and_reduce_across_tp(out_TD, x_TD)


class Llama4TransformerBlock(TransformerBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        pass

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ):
        attn_out = self.attention(self.attention_norm(x), attention_metadata, positions)
        remat.recompute_needs_tensor(attn_out)
        h = x + attn_out
        ffn_input = self.ffn_norm(h)
        if isinstance(self.feed_forward, DenseFeedForward):
            ffn_out = self.feed_forward(ffn_input)
        else:
            ffn_out = self.feed_forward(
                ffn_input,
                padding_mask_T=padding_mask,
                aux_loss_denominator=aux_loss_denominator,
            )
        return remat.region(
            torch.add, self.remat_region_name("ffn_residual"), recompute=False
        )(h, ffn_out)


class Llama4Model(Decoder):
    """The text model."""

    state_dict_adapter_cls = Llama4StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(
                regions=["loss", "fused_binary_activation", "rope"]
            )
        )


class Llama4MultimodalModel(Llama4Model, MultimodalModel):
    """Text model plus the vision tower and its projector.

    ``pixel_values`` are the ``(tiles, 3, size, size)`` output of the HF image
    processor. Their features replace, in order, the ``image_token_id`` tokens.
    """

    state_dict_adapter_cls = Llama4MultimodalStateDictAdapter
    multimodal_encoder_fqns = ("vision_encoder",)

    @dataclass(kw_only=True, slots=True)
    class Config(Llama4Model.Config, MultimodalModel.Config):
        vision_encoder: Llama4VisionEncoder.Config | None
        image_token_id: int

    def __init__(self, config: Config):
        super().__init__(config)
        self.image_token_id = config.image_token_id
        self.vision_encoder = (
            None if config.vision_encoder is None else config.vision_encoder.build()
        )

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata=None,
        *,
        pixel_values: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ):
        h = tokens
        if self.tok_embeddings is not None:
            h = self.tok_embeddings(tokens)
            if pixel_values is not None:
                assert self.vision_encoder is not None
                features_VD = self.vision_encoder(pixel_values).flatten(0, 1)
                mask_T = tokens == self.image_token_id
                if int(mask_T.sum()) != features_VD.shape[0]:
                    raise ValueError(
                        f"{int(mask_T.sum())} image tokens for "
                        f"{features_VD.shape[0]} image features"
                    )
                h = maybe_gather_tp_input(self.tok_embeddings, h)
                h = h.masked_scatter(mask_T[:, None], features_VD.to(h.dtype))
                h = replicate_to_residual(h)
        return self.forward_embeddings(
            h,
            positions,
            attention_metadata,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
        )
