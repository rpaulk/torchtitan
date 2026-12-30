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

The released weights are under OpenMDW-1.1.
"""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.attention import (
    FlexAttentionMetadata,
    GQAttention,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.nn_modules import RMSNorm

from .state_dict_adapter import AFMoEStateDictAdapter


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
