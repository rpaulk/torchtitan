# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Nemotron-Labs-Diffusion: a Ministral 3 decoder trained on two streams at once.

The training batch is ``[noisy stream || clean stream]``, each half one copy of
the same rows. One FlexAttention mask implements the checkpoint's ``block_diff``
pattern, so the same weights learn masked block diffusion (noisy half) and
next-token prediction (clean half). Without the dual stream the model is a plain
causal decoder.
"""

from dataclasses import dataclass, field

import torch
import torch_remat as remat
from torch.nn.attention.flex_attention import BlockMask

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.attention import (
    create_attention_mask,
    FlexInnerAttention,
    GQAttention,
)
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.llama3.model import Llama3TransformerBlock

from .state_dict_adapter import NemotronLabsDiffusionStateDictAdapter


def dual_stream_mask(
    positions: torch.Tensor,
    blocks: torch.Tensor,
    *,
    block_size: int | tuple[int, int],
) -> BlockMask:
    """Mask over ``[noisy || clean]``, each half ``T`` tokens of the same rows.

    Within one document (the clean half's ``positions`` restart at 0):

    - noisy -> noisy: the same block, in both directions;
    - noisy -> clean: earlier blocks only;
    - clean -> clean: causal;
    - clean -> noisy: never.

    Args:
        positions: ``[2T]``; only the clean half marks document starts.
        blocks: ``[2T]`` block index of every token within its document.
        block_size: FlexAttention's sparsity block size.
    """
    num_tokens = positions.shape[0]
    half = num_tokens // 2
    documents = torch.cumsum(positions[half:] == 0, 0)
    documents = torch.cat([documents, documents])
    rows = torch.arange(half, device=positions.device)
    rows = torch.cat([rows, rows])

    def mask_mod(batch, head, q_idx, kv_idx):
        noisy_q, noisy_kv = q_idx < half, kv_idx < half
        same_block = blocks[q_idx] == blocks[kv_idx]
        earlier_block = blocks[q_idx] > blocks[kv_idx]
        causal = rows[q_idx] >= rows[kv_idx]
        allowed = (
            (noisy_q & noisy_kv & same_block)
            | (noisy_q & ~noisy_kv & earlier_block)
            | (~noisy_q & ~noisy_kv & causal)
        )
        return allowed & (documents[q_idx] == documents[kv_idx])

    return create_attention_mask(
        mask_mod,
        1,
        None,
        num_tokens,
        num_tokens,
        device=positions.device,
        BLOCK_SIZE=block_size,
    )


class DualStreamFlexInnerAttention(FlexInnerAttention):
    """FlexAttention whose BlockMask is ``dual_stream_mask``."""

    @dataclass(kw_only=True, slots=True)
    class Config(FlexInnerAttention.Config):
        diffusion_block_size: int = 32

        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> BlockMask:
            del padding_mask, max_num_documents, max_context_length
            return dual_stream_mask(
                positions,
                positions // self.diffusion_block_size,
                block_size=self.block_size,
            )


class NemotronLabsAttention(GQAttention):
    """GQA with the reference's long-context query scaling.

    Queries at position ``p`` are multiplied by
    ``1 + beta * log(1 + floor(p / original_seq_len))``, which is 1 below
    ``original_seq_len``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(GQAttention.Config):
        long_context_beta: float
        original_seq_len: int

    def __init__(self, config: Config):
        super().__init__(config)
        self.long_context_beta = config.long_context_beta
        self.original_seq_len = config.original_seq_len
        # YaRN's attention factor is mscale/mscale_all_dim = 1 for these models.
        self.scaling = self.head_dim**-0.5

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xq_THK, xk_THK, xv_THV = self.qkv_linear(x_TD)
        assert self.rope is not None and positions is not None
        remat.recompute_needs_tensor(xq_THK, xk_THK)
        xq_THK, xk_THK = self.rope(xq_THK, xk_THK, positions)
        extensions = torch.div(positions, self.original_seq_len, rounding_mode="floor")
        query_scale = 1.0 + self.long_context_beta * torch.log1p(extensions.float())
        xq_THK = xq_THK * query_scale.view(-1, 1, 1).to(xq_THK.dtype)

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


class NemotronLabsDiffusionModel(Decoder):
    state_dict_adapter_cls = NemotronLabsDiffusionStateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        dim: int = 4096
        vocab_size: int = 131072
        mask_token_id: int = 100
        diffusion_block_size: int = 32
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(
                regions=["loss", "fused_binary_activation", "rope"]
            )
        )

    def __init__(self, config: Config):
        super().__init__(config)

    def preprocess_inputs(self, input_dict, *, parallelism_context, **kwargs):
        inner = self.config.layers[0].attention.inner_attention
        dual_stream = isinstance(inner, DualStreamFlexInnerAttention.Config)
        if dual_stream and (
            parallelism_context.cp_enabled or parallelism_context.pp_enabled
        ):
            raise NotImplementedError(
                "The dual-stream mask needs both streams on one rank: CP and PP "
                "are not supported."
            )
        return super().preprocess_inputs(
            input_dict, parallelism_context=parallelism_context, **kwargs
        )


__all__ = [
    "DualStreamFlexInnerAttention",
    "Llama3TransformerBlock",
    "NemotronLabsAttention",
    "NemotronLabsDiffusionModel",
    "dual_stream_mask",
]
