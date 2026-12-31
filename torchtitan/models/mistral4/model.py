# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mistral 4 text model (Mistral Small 4), matching transformers ``Mistral4ForCausalLM``.

DeepSeek-V3-style decoder: multi-head latent attention with YaRN RoPE and llama-4
query scaling, and a softmax-routed MoE with a shared expert. Every operation runs in
the precision HF uses. The released checkpoints are Mistral 3 multimodal; vision is
not ported.
"""

import math
from dataclasses import dataclass, field

import spmd_types as spmd
import torch
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common import RMSNorm, RoPE
from torchtitan.models.common.attention import Attention, InnerAttention
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.linear import Linear
from torchtitan.models.gemma4.moe import Gemma4GroupedLinear

from .state_dict_adapter import Mistral4StateDictAdapter


class Mistral4RMSNorm(RMSNorm):
    """HF Mistral4RMSNorm: normalize in fp32, cast back, then multiply by the weight."""

    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = input.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * x.to(input.dtype)).to(input.dtype)


class Mistral4RoPE(RoPE):
    """HF Mistral4 RoPE: YaRN frequencies, cos/sin cast to the activation dtype.

    With ``interleave``, pairs ``(x[2i], x[2i+1])`` are rotated and written back as two
    halves (all first elements, then all second elements), as HF does.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(RoPE.Config):
        factor: float
        beta_fast: float
        beta_slow: float
        original_max_position_embeddings: int
        attention_factor_scale: float = 1.0
        """HF's ``attention_factor``, multiplied into cos and sin."""
        truncate: bool = True
        interleave: bool = True

    def _precompute_cache(self) -> torch.Tensor:
        """``[max_context_length, dim]``: cos then sin of each frequency pair, fp32."""
        cfg = self.config
        dim, base = cfg.dim, cfg.theta
        # transformers _compute_yarn_parameters, on the CPU in fp32.
        exponents = torch.arange(0, dim, 2, dtype=torch.float32, device="cpu")
        pos_freqs = base ** (exponents / dim)

        def correction_dim(rotations: float) -> float:
            return (
                dim
                * math.log(
                    cfg.original_max_position_embeddings / (rotations * 2 * math.pi)
                )
            ) / (2 * math.log(base))

        low, high = correction_dim(cfg.beta_fast), correction_dim(cfg.beta_slow)
        if cfg.truncate:
            low, high = math.floor(low), math.ceil(high)
        low, high = max(low, 0), min(high, dim - 1)
        if low == high:
            high += 0.001
        ramp = torch.arange(dim // 2, dtype=torch.float32, device="cpu")
        extrapolation = 1 - torch.clamp((ramp - low) / (high - low), 0, 1)
        inv_freq = (1.0 / (cfg.factor * pos_freqs)) * (1 - extrapolation) + (
            1.0 / pos_freqs
        ) * extrapolation
        positions = torch.arange(
            cfg.max_context_length, dtype=torch.float32, device="cpu"
        )
        angles = torch.outer(positions, inv_freq)
        cache = torch.cat([angles.cos(), angles.sin()], dim=-1)
        # pyrefly: ignore [bad-argument-type]
        return (cache * cfg.attention_factor_scale).to(torch.get_default_device())

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate ``[T, H, dim]`` ``query`` and ``[T, 1, dim]`` ``key``."""
        cos, sin = self.cache[positions].unsqueeze(1).to(query.dtype).chunk(2, dim=-1)

        def rotate(x: torch.Tensor) -> torch.Tensor:
            if self.config.interleave:
                x1, x2 = x[..., 0::2], x[..., 1::2]
            else:
                x1, x2 = x.chunk(2, dim=-1)
            return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

        return rotate(query), rotate(key)


class Mistral4Attention(Attention):
    """Multi-head latent attention, as HF ``Mistral4Attention``."""

    @dataclass(kw_only=True, slots=True)
    class Config(Attention.Config):
        dim: int
        qk_nope_head_dim: int
        qk_rope_head_dim: int
        v_head_dim: int
        kv_lora_rank: int
        # Either wq, or wq_a + q_norm + wq_b.
        wq: Linear.Config | None = None
        wq_a: Linear.Config | None = None
        q_norm: RMSNorm.Config | None = None
        wq_b: Linear.Config | None = None
        wkv_a: Linear.Config
        kv_norm: RMSNorm.Config
        wkv_b: Linear.Config
        wo: Linear.Config
        rope: Mistral4RoPE.Config
        scaling: float
        """Softmax scale, including YaRN's mscale."""
        llama_4_scaling_beta: float

        @property
        def softmax_scale(self) -> float:
            return self.scaling

        def flops(self, positions: torch.Tensor) -> int:
            from torchtitan.models.common.flops import quadratic_attention_flops

            return quadratic_attention_flops(
                num_heads=self.n_heads,
                qk_head_dim=self.qk_nope_head_dim + self.qk_rope_head_dim,
                v_head_dim=self.v_head_dim,
                num_keys=positions + 1,
            )

    def __init__(self, config: Config):
        super().__init__()
        self.n_heads = config.n_heads
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.scaling = config.scaling
        self.llama_4_scaling_beta = config.llama_4_scaling_beta
        self.original_max_position_embeddings = (
            config.rope.original_max_position_embeddings
        )
        self.wq = config.wq.build() if config.wq is not None else None
        self.wq_a = config.wq_a.build() if config.wq_a is not None else None
        self.q_norm = config.q_norm.build() if config.q_norm is not None else None
        self.wq_b = config.wq_b.build() if config.wq_b is not None else None
        self.wkv_a = config.wkv_a.build()
        self.kv_norm = config.kv_norm.build()
        self.wkv_b = config.wkv_b.build()
        self.rope = config.rope.build()
        self.inner_attention: InnerAttention = config.inner_attention.build()
        self.wo = config.wo.build()

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata: object,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # TP is rejected by Mistral4Model.parallelize, so every tensor here is whole.
        with spmd.no_typecheck():
            out = self._forward(x_TD, attention_metadata, positions)
        if spmd.is_type_checking():
            spmd.assert_type_like(out, x_TD)
        return out

    def _forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata: object,
        positions: torch.Tensor | None,
    ) -> torch.Tensor:
        num_tokens = x_TD.shape[0]
        if positions is None:
            positions = torch.arange(num_tokens, device=x_TD.device)
        positions = positions.reshape(-1)
        if self.wq is not None:
            q = self.wq(x_TD)
        else:
            assert self.wq_a is not None and self.q_norm is not None
            assert self.wq_b is not None
            q = self.wq_a(x_TD)
            remat.recompute_needs_tensor(q)
            q = self.wq_b(self.q_norm(q))
        kv = self.wkv_a(x_TD)
        remat.recompute_needs_tensor(q, kv)
        q = q.view(num_tokens, self.n_heads, -1)
        kv_latent, k_rope = kv.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_latent = self.kv_norm(kv_latent)
        q_nope, q_rope = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q_rope, k_rope = self.rope(q_rope, k_rope.unsqueeze(1), positions)

        # llama-4 scaling: 1 below original_max_position_embeddings.
        scale = (
            1
            + self.llama_4_scaling_beta
            * torch.log(  # noqa: TOR106 (log1p would change numerics)
                1 + torch.floor(positions / self.original_max_position_embeddings)
            )
        )
        q = torch.cat([q_nope, q_rope], dim=-1) * scale.to(q.dtype)[:, None, None]

        kv_heads = self.wkv_b(kv_latent).view(num_tokens, self.n_heads, -1)
        k_nope, v = kv_heads.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k = torch.cat([k_nope, k_rope.expand(-1, self.n_heads, -1)], dim=-1)

        out = self.inner_attention(
            q,
            k,
            v,
            attention_metadata=attention_metadata,
            scale=self.scaling,
        )
        remat.recompute_needs_tensor(out)
        return self.wo(out.contiguous().view(num_tokens, -1))


class Mistral4MoE(FeedForward):
    """HF ``Mistral4MoE``: softmax router, routed experts and a shared expert.

    Unlike ``torchtitan.models.common.moe.MoE``, the router, the experts and the
    score-weighted products all run in the activations' dtype, as in HF: the common
    module scores the router in fp32, casts the experts to bfloat16 and multiplies
    the scores in fp32.
    Expert parallelism is not supported.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(FeedForward.Config):
        num_experts: int
        top_k: int
        gate: Linear.Config
        experts_w13: Gemma4GroupedLinear.Config
        experts_w2: Gemma4GroupedLinear.Config
        shared_experts: FeedForward.Config
        num_groups: int = 1
        topk_groups: int = 1
        norm_topk_prob: bool = True
        routed_scaling_factor: float = 1.0

        def __post_init__(self) -> None:
            if self.num_experts % self.num_groups != 0:
                raise ValueError(
                    f"num_experts ({self.num_experts}) must be divisible by "
                    f"num_groups ({self.num_groups})."
                )

    def __init__(self, config: Config):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.num_groups = config.num_groups
        self.topk_groups = config.topk_groups
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.gate = config.gate.build()
        self.experts_w13 = config.experts_w13.build()
        self.experts_w2 = config.experts_w2.build()
        self.shared_experts = config.shared_experts.build()

    def route(self, x_TD: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Top-k weights and expert ids, ``(T, K)``."""
        scores = self.gate(x_TD).softmax(-1)
        choice = scores
        if self.num_groups > 1:
            grouped = scores.unflatten(-1, (self.num_groups, -1))
            group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)
            selected = group_scores.topk(self.topk_groups, dim=-1, sorted=False)[1]
            keep = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(
                -1, selected, True
            )
            # HF fills 0 (not -inf) for the experts of unselected groups.
            choice = grouped.masked_fill(~keep.unsqueeze(-1), 0.0).flatten(-2)
        index = choice.topk(self.top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, index)
        if self.norm_topk_prob:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return weights * self.routed_scaling_factor, index

    def routed(
        self, x_TD: torch.Tensor, weights_TK: torch.Tensor, ids_TK: torch.Tensor
    ) -> torch.Tensor:
        ids_N = ids_TK.flatten()
        perm = torch.argsort(ids_N, stable=True)
        offsets_E = torch.searchsorted(
            ids_N[perm],
            torch.arange(self.num_experts, device=ids_N.device),
            right=True,
        ).to(torch.int32)
        routed_input = x_TD[perm // self.top_k]
        remat.recompute_needs_tensor(routed_input)
        gate_up = self.experts_w13(routed_input, offsets_E)
        remat.recompute_needs_tensor(gate_up)
        hidden = F.silu(gate_up[:, 0]) * gate_up[:, 1]
        out = self.experts_w2(hidden, offsets_E)
        inverse = torch.empty_like(perm).scatter_(
            0, perm, torch.arange(perm.shape[0], device=perm.device)
        )
        # The gather and weighted sum read the expert outputs with bare ops.
        remat.recompute_needs_tensor(out, weights_TK)
        rows_TKD = out[inverse].unflatten(0, ids_TK.shape)
        # As HF's grouped/batched experts: each product rounds in the activation
        # dtype, then one sum over the routes (fp32 accumulator).
        return (rows_TKD * weights_TK.unsqueeze(-1)).sum(dim=1).to(x_TD.dtype)

    def forward(self, x_TD: torch.Tensor) -> torch.Tensor:
        # Routing is data dependent and EP/TP are rejected, so skip the SPMD check.
        with spmd.no_typecheck():
            weights_TK, ids_TK = self.route(x_TD)
            out = self.routed(x_TD, weights_TK, ids_TK) + self.shared_experts(x_TD)
        if spmd.is_type_checking():
            spmd.assert_type_like(out, x_TD)
        return out


class Mistral4TransformerBlock(TransformerBlock):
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
        attention_metadata: object,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del padding_mask, aux_loss_denominator
        attn_out = self.attention(self.attention_norm(x), attention_metadata, positions)
        remat.recompute_needs_tensor(attn_out)
        x = x + attn_out
        return x + self.feed_forward(self.ffn_norm(x))


class Mistral4Model(Decoder):
    state_dict_adapter_cls = Mistral4StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        dim: int = 4096
        vocab_size: int = 131072
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(regions=["loss"])
        )

    def __init__(self, config: Config):
        super().__init__(config)

    def parallelize(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
        local_compile: LocalCompileConfig,
        activation_remat: ActivationRematConfig | None,
        dump_folder: str,
    ) -> "Mistral4Model":
        for degree in (
            "tensor_parallel_degree",
            "context_parallel_degree",
            "expert_parallel_degree",
        ):
            if getattr(parallelism, degree) > 1:
                raise ValueError(f"Mistral 4 does not support {degree} > 1.")
        return super().parallelize(
            parallelism_context=parallelism_context,
            precision=precision,
            parallelism=parallelism,
            local_compile=local_compile,
            activation_remat=activation_remat,
            dump_folder=dump_folder,
        )
