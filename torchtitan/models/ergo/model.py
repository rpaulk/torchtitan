# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Amazon Ergo, as transformers' ``ErgoForCausalLM``.

- The residual stream, every norm, the two residual gates of each block, the
  token embedding, the router weight, the per-expert norms and the router bias
  are fp32. Attention, the MLPs and the experts compute in the weights' dtype.
- Each block normalizes before and after attention and before and after the
  feed-forward, and mixes each branch into the residual with a learned gate.
- Sliding-window layers use RoPE on interleaved pairs, with fp64 angles;
  full-attention layers use no positions.
- The first layers have a dense ``relu2`` MLP. The rest have routed experts and
  one shared expert, both followed by an RMSNorm (one per routed expert).
- The router takes the top k of ``sigmoid(logits) + bias``, renormalizes the
  unbiased scores, multiplies by the routed scaling factor and rounds them to
  the activations' dtype, as HF does.

Expert parallelism and FSDP are supported; tensor and context parallelism are not.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
import torch_remat as remat
from torch import nn

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import (
    FlexAttentionMetadata,
    GQAttention,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.embedding import VocabParallelEmbedding
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.models.common.moe import MoE, RoutedExperts, TokenChoiceTopKRouter
from torchtitan.models.common.moe.token_dispatcher import EPDispatchMetadata
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.rope import CosSinRoPE
from torchtitan.models.gemma4.moe import Gemma4GroupedLinear
from torchtitan.tools.utils import set_default_dtype

from .state_dict_adapter import ErgoStateDictAdapter


def _rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm with the weight applied in fp32, rounded to the input's dtype."""
    return F.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps).to(x.dtype)


class ErgoRMSNorm(RMSNorm):
    """HF ``ErgoRMSNorm``. The weight is created in fp32."""

    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        pass

    def __init__(self, config: Config):
        with set_default_dtype(torch.float32):
            super().__init__(config)
        self.eps = config.eps

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # pyrefly: ignore [bad-argument-type]
        return _rms_norm_fp32(input, self.weight, self.eps)


class ErgoEmbedding(VocabParallelEmbedding):
    """Token embedding with an fp32 table, as HF keeps it."""

    @dataclass(kw_only=True, slots=True)
    class Config(VocabParallelEmbedding.Config):
        pass

    def __init__(self, config: Config):
        with set_default_dtype(torch.float32):
            super().__init__(config)


class ErgoLMHead(Linear):
    """HF ``ErgoLinearWithFP32Output``: operands rounded to the weight's dtype,
    accumulated and returned in fp32.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        pass

    def _linear(self, input, weight, bias):
        with torch.autocast(input.device.type, enabled=False):
            return F.linear(input.to(weight.dtype).float(), weight.float())


class ErgoRouterGate(HiMidLoLinear):
    """The router projection: the fp32 weight is rounded to the input's dtype and
    the matmul accumulates in fp32, as HF.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(HiMidLoLinear.Config):
        pass

    def __init__(self, config: Config):
        with set_default_dtype(torch.float32):
            super().__init__(config)

    def _linear(self, input, weight, bias):
        with torch.autocast(input.device.type, enabled=False):
            return F.linear(input.float(), weight.to(input.dtype).float())


class ErgoRouter(TokenChoiceTopKRouter):
    """Stock top-k router whose weights are rounded to the input's dtype."""

    @dataclass(kw_only=True, slots=True)
    class Config(TokenChoiceTopKRouter.Config):
        pass

    def forward(self, x_TD: torch.Tensor, expert_bias_E=None, **kwargs):
        scores_TK, ids_TK, routing_map_TE = super().forward(
            x_TD, expert_bias_E, **kwargs
        )
        return scores_TK.to(x_TD.dtype).float(), ids_TK, routing_map_TE


class ErgoDownLinear(Gemma4GroupedLinear):
    """The experts' down projection and their per-expert RMSNorm weights."""

    @dataclass(kw_only=True, slots=True)
    class Config(Gemma4GroupedLinear.Config):
        eps: float = 1e-12

    def __init__(self, config: Config):
        super().__init__(config)
        self.eps = config.eps
        self.norm_weight = nn.Parameter(
            torch.empty(config.group_size, config.out_features, dtype=torch.float32)
        )

    def expert_norm(
        self, rows_RD: torch.Tensor, offsets_E: torch.Tensor
    ) -> torch.Tensor:
        """RMSNorm each expert's rows with that expert's weight."""
        counts_E = torch.diff(offsets_E, prepend=offsets_E.new_zeros(1))
        expert_ids_R = torch.arange(
            counts_E.shape[0], device=offsets_E.device
        ).repeat_interleave(counts_E, output_size=rows_RD.shape[0])
        normalized = F.rms_norm(rows_RD.float(), (rows_RD.shape[-1],), eps=self.eps)
        return (normalized * self.norm_weight[expert_ids_R]).to(rows_RD.dtype)


class ErgoRoutedExperts(RoutedExperts):
    """``relu2`` experts in the input's dtype, each followed by its own RMSNorm.

    ``w13`` is the up projection (no gate) and ``w2`` the down projection.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(RoutedExperts.Config):
        def __post_init__(self) -> None:
            if self.w13.group_size != self.w2.group_size:
                raise ValueError("w13 and w2 must contain the same number of experts")
            if self.w13.num_linears != 1 or self.w2.num_linears != 1:
                raise ValueError("Ergo experts have no gate projection")
            if self.output_postprocess is not None:
                raise ValueError("ErgoRoutedExperts has no output_postprocess")

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        routing_map_TE: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del padding_mask_T
        routed_input_RD, num_tokens_e, metadata = self.token_dispatcher.dispatch(
            x_TD, topk_scores_TK, topk_expert_ids_TK, routing_map_TE
        )
        offsets_E = torch.cumsum(num_tokens_e, dim=0, dtype=torch.int32)
        remat.recompute_needs_tensor(routed_input_RD)
        up_RF = self.w13(routed_input_RD, offsets_E)
        remat.recompute_needs_tensor(up_RF)
        hidden_RF = F.relu(up_RF).square()
        out_RD = self.w2(hidden_RF, offsets_E)
        remat.recompute_needs_tensor(out_RD)
        out_RD = self.w2.expert_norm(out_RD, offsets_E)
        if isinstance(metadata, EPDispatchMetadata):
            # These dispatchers expect the scores to be applied by the experts.
            remat.recompute_needs_tensor(out_RD, metadata.scores_R)
            out_RD = (out_RD * metadata.scores_R.reshape(-1, 1).float()).to(out_RD)
        return self.token_dispatcher.combine(out_RD, metadata, x_TD)


class ErgoMLP(Module):
    """``down(relu2(up(x)))``; the shared expert also normalizes the output."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        up_proj: Linear.Config
        down_proj: Linear.Config
        norm: ErgoRMSNorm.Config | None = None

    def __init__(self, config: Config):
        super().__init__()
        self.up_proj = config.up_proj.build()
        self.down_proj = config.down_proj.build()
        self.norm = config.norm.build() if config.norm is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up = self.up_proj(x)
        remat.recompute_needs_tensor(up)
        out = self.down_proj(F.relu(up).square())
        if self.norm is None:
            return out
        remat.recompute_needs_tensor(out)
        return self.norm(out)


class ErgoResidualGate(Module):
    """``g * branch + sqrt(1 + g) * exp(-softplus(w) / 2) * residual`` in fp32,
    with ``g = sigmoid(w)``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int

    def __init__(self, config: Config):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(config.dim, dtype=torch.float32))

    def forward(self, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        weight = self.weight.float()
        branch_gate = weight.sigmoid()
        residual_gate = torch.sqrt(1.0 + branch_gate) * torch.exp(
            -0.5 * F.softplus(weight)
        )
        return branch_gate * branch + residual_gate * residual


class ErgoRoPE(CosSinRoPE):
    """RoPE on interleaved pairs ``(x[2i], x[2i+1])`` with angles computed in fp64."""

    @dataclass(kw_only=True, slots=True)
    class Config(CosSinRoPE.Config):
        pass

    def _precompute_cache(self) -> torch.Tensor:
        cfg = self.config
        # On the CPU, as HF computes its inverse frequencies when loading.
        exponents = torch.arange(0, cfg.dim, 2, dtype=torch.float32, device="cpu")
        inv_freq = (1.0 / (cfg.theta ** (exponents / cfg.dim))).double()
        positions = torch.arange(
            cfg.max_context_length, dtype=torch.float64, device="cpu"
        )
        angles = (positions[:, None] * inv_freq).repeat_interleave(2, dim=-1)
        cache = torch.cat([angles.cos().float(), angles.sin().float()], dim=-1)
        return cache.to(torch.get_default_device())

    @staticmethod
    def apply_rotary_emb(query, key, rope_cache, *, inverse: bool = False):
        if inverse:
            raise NotImplementedError("ErgoRoPE does not support inverse rotation.")
        head_dim = query.shape[-1]
        cos = rope_cache[..., :head_dim]
        sin = rope_cache[..., head_dim:]

        def rotate(x: torch.Tensor) -> torch.Tensor:
            x_f = x.float()
            pairs = torch.stack([-x_f[..., 1::2], x_f[..., ::2]], dim=-1).flatten(-2)
            return (x_f * cos + pairs * sin).type_as(x)

        if key is None:
            return rotate(query)
        return rotate(query), rotate(key)


class ErgoAttention(GQAttention):
    """``GQAttention``, plus the Q/K scale of ``global_attention_scale``."""

    @dataclass(kw_only=True, slots=True)
    class Config(GQAttention.Config):
        qk_scale: float | None = None
        """Factor on the attention logits; HF multiplies Q and K by its root."""

    def __init__(self, config: Config):
        super().__init__(config)
        self.qk_scale = config.qk_scale

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xq_THK, xk_THK, xv_THV = self.qkv_linear(x_TD)
        assert self.q_norm is not None and self.k_norm is not None
        remat.recompute_needs_tensor(xq_THK)
        xq_THK = self.q_norm(xq_THK)
        remat.recompute_needs_tensor(xk_THK)
        xk_THK = self.k_norm(xk_THK)
        if self.rope is not None:
            remat.recompute_needs_tensor(xq_THK, xk_THK)
            xq_THK, xk_THK = self.rope(xq_THK, xk_THK, positions)
        if self.qk_scale is not None:
            # HF rounds the root to Q's dtype before multiplying.
            scale = torch.tensor(self.qk_scale**0.5, device=xq_THK.device)
            remat.recompute_needs_tensor(xq_THK, xk_THK)
            xq_THK = xq_THK * scale.to(xq_THK.dtype)
            xk_THK = xk_THK * scale.to(xk_THK.dtype)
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


class ErgoTransformerBlock(TransformerBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        post_attention_norm: ErgoRMSNorm.Config
        post_ffn_norm: ErgoRMSNorm.Config
        attention_gate: ErgoResidualGate.Config
        ffn_gate: ErgoResidualGate.Config

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.post_attention_norm = config.post_attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.post_ffn_norm = config.post_ffn_norm.build()
        self.attention_gate = config.attention_gate.build()
        self.ffn_gate = config.ffn_gate.build()

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ):
        # pyrefly: ignore [missing-attribute]
        branch_dtype = self.attention.wo.weight.dtype

        h = self.attention_norm(x).to(branch_dtype)
        h = self.attention(h, attention_metadata, positions)
        remat.recompute_needs_tensor(h)
        h = self.post_attention_norm(h.float())
        x = self.attention_gate(h, x)

        remat.recompute_needs_tensor(x)
        h = self.ffn_norm(x).to(branch_dtype)
        if isinstance(self.feed_forward, MoE):
            h = self.feed_forward(
                h,
                padding_mask_T=padding_mask,
                aux_loss_denominator=aux_loss_denominator,
            )
        else:
            h = self.feed_forward(h)
        remat.recompute_needs_tensor(h)
        h = self.post_ffn_norm(h.float())
        return self.ffn_gate(h, x)


class ErgoModel(Decoder):
    state_dict_adapter_cls = ErgoStateDictAdapter

    @classmethod
    def _register_optimizer_hooks(
        cls, optimizers, model_parts, parallelism_context
    ) -> None:
        from torchtitan.models.common.moe import register_moe_load_balancing_hook

        register_moe_load_balancing_hook(optimizers, model_parts, parallelism_context)

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        dim: int = 8192
        vocab_size: int = 262144
        # Compiled bf16 math can round differently from HF's, so only the loss.
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(regions=["loss"])
        )
