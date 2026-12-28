# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Zamba2: Mamba-2 layers, some preceded by one of a few shared attention blocks.

At a hybrid layer the shared block reads the running hidden state concatenated
with the token embeddings. A per-layer linear maps its output back into the
input of that layer's Mamba-2 mixer. LoRA adapters, one per hybrid layer,
specialize the shared block. The mixer is Falcon-H1's, whose arithmetic is
Zamba2's.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
import torch_remat as remat
import spmd_types as spmd

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.base.module import Module, ModuleDict
from torchtitan.models.common import Linear, RMSNorm
from torchtitan.models.common.attention import (
    Attention,
    AttentionMetadataMap,
    FlexAttentionMetadata,
    GQAttention,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.flops import active_parameter_flops_per_token
from torchtitan.models.falcon_h1.mamba import FalconH1Mamba

from .state_dict_adapter import Zamba2StateDictAdapter

__all__ = [
    "Zamba2Attention",
    "Zamba2FeedForward",
    "Zamba2HybridLayer",
    "Zamba2LoRA",
    "Zamba2MambaLayer",
    "Zamba2Model",
    "Zamba2RMSNorm",
    "Zamba2SharedBlock",
]


class Zamba2RMSNorm(RMSNorm):
    """HF's rounding: normalize in fp32, cast to the input dtype, then scale."""

    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = input.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(input.dtype)


class Zamba2LoRA(Module):
    """``up(down(x))``: a shared block's correction for one hybrid layer."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        down: Linear.Config
        up: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.down = config.down.build()
        self.up = config.up.build()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


class Zamba2Attention(GQAttention):
    """Causal attention over the concatenated input, with scale
    ``(head_dim / 2) ** -0.5`` and optional per-hybrid-layer Q, K, V adapters."""

    @dataclass(kw_only=True, slots=True)
    class Config(GQAttention.Config):
        softmax_scaling: float
        # Hybrid layers that use this block and have their own Q/K/V adapters.
        adapter_indices: tuple[int, ...] = ()
        q_adapter: Zamba2LoRA.Config | None = None
        k_adapter: Zamba2LoRA.Config | None = None
        v_adapter: Zamba2LoRA.Config | None = None

        @property
        def softmax_scale(self) -> float | None:
            return self.softmax_scaling

    def __init__(self, config: Config):
        super().__init__(config)
        self.scaling = config.softmax_scaling
        for name in ("q_adapter", "k_adapter", "v_adapter"):
            adapter = getattr(config, name)
            setattr(
                self,
                f"{name}s",
                None
                if adapter is None
                else ModuleDict(
                    {str(i): adapter.build() for i in config.adapter_indices}
                ),
            )

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
        positions: torch.Tensor | None = None,
        *,
        adapter_idx: int = 0,
    ) -> torch.Tensor:
        xq_THK, xk_THK, xv_THV = self.qkv_linear(x_TD)
        if self.q_adapters is not None:
            remat.recompute_needs_tensor(xq_THK, xk_THK, xv_THV)
            deltas = []
            for adapters, target in (
                (self.q_adapters, xq_THK),
                (self.k_adapters, xk_THK),
                (self.v_adapters, xv_THV),
            ):
                delta = adapters[str(adapter_idx)](x_TD)
                remat.recompute_needs_tensor(delta)
                deltas.append((target, delta))
            with spmd.no_typecheck():
                xq_THK, xk_THK, xv_THV = (
                    t + delta.view(t.shape) for t, delta in deltas
                )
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
        remat.recompute_needs_tensor(out_THV)
        out_THV = out_THV.contiguous()
        return self.wo(out_THV.view(out_THV.shape[0], -1))


class Zamba2FeedForward(FeedForward):
    """``down(gelu(g) * u)`` where ``[g, u] = gate_up(x) + adapter[i](x)``.

    ``gate_up`` is one flat ``[2F, D]`` weight, as in HF, not the stacked
    ``[2, F, D]`` of ``DenseFeedForward``: the shared blocks land in FSDP's root
    unit, which shards dim 0.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(FeedForward.Config):
        gate_up: Linear.Config
        w2: Linear.Config
        adapter_indices: tuple[int, ...]
        adapter: Zamba2LoRA.Config

    def __init__(self, config: Config):
        super().__init__()
        self.gate_up = config.gate_up.build()
        self.w2 = config.w2.build()
        self.adapters = ModuleDict(
            {str(i): config.adapter.build() for i in config.adapter_indices}
        )

    def forward(self, x: torch.Tensor, *, adapter_idx: int = 0) -> torch.Tensor:
        gate_up = self.gate_up(x)
        delta = self.adapters[str(adapter_idx)](x)
        remat.recompute_needs_tensor(gate_up, delta)
        gate, up = (gate_up + delta).chunk(2, dim=-1)
        hidden = F.gelu(gate) * up
        remat.recompute_needs_tensor(hidden)
        return self.w2(hidden)


class Zamba2SharedBlock(Module):
    """Attention and MLP without residuals, shared by several hybrid layers."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        attention: Zamba2Attention.Config
        feed_forward: Zamba2FeedForward.Config
        attention_norm: Zamba2RMSNorm.Config
        ffn_norm: Zamba2RMSNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()

    def forward(
        self,
        x: torch.Tensor,
        embeddings: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
        positions: torch.Tensor,
        *,
        adapter_idx: int,
    ) -> torch.Tensor:
        h = torch.cat([x, embeddings], dim=-1)
        h = self.attention_norm(h)
        remat.recompute_needs_tensor(h)
        h = self.attention(h, attention_metadata, positions, adapter_idx=adapter_idx)
        remat.recompute_needs_tensor(h)
        h = self.ffn_norm(h)
        remat.recompute_needs_tensor(h)
        return self.feed_forward(h, adapter_idx=adapter_idx)


class Zamba2MambaLayer(Module):
    """``x + mamba(norm(x + extra))``."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        mamba_norm: Zamba2RMSNorm.Config
        mamba: FalconH1Mamba.Config

    def __init__(self, config: Config):
        super().__init__()
        self.mamba_norm = config.mamba_norm.build()
        self.mamba = config.mamba.build()

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        extra: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = x
        if extra is not None:
            remat.recompute_needs_tensor(extra)
            h = x + extra
        h = self.mamba_norm(h)
        remat.recompute_needs_tensor(h)
        out = self.mamba(h, positions)
        remat.recompute_needs_tensor(out)
        return x + out


class Zamba2HybridLayer(Zamba2MambaLayer):
    """A Mamba layer fed by a shared block.

    The block is owned by the model. This layer only holds a reference, so the
    block's weights are registered, saved and sharded once.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Zamba2MambaLayer.Config):
        block_id: int
        hybrid_idx: int
        linear: Linear.Config

    def __init__(self, config: Config):
        super().__init__(config)
        self.block_id = config.block_id
        self.hybrid_idx = config.hybrid_idx
        self.linear = config.linear.build()
        self._shared: tuple[Zamba2SharedBlock, ...] = ()

    def set_shared_block(self, block: Zamba2SharedBlock) -> None:
        # In a tuple, so that nn.Module does not register it as a child.
        self._shared = (block,)

    def configure_remat_regions(
        self,
        save_patterns: Sequence[str],
        recompute_patterns: Sequence[str] = (),
    ) -> None:
        super().configure_remat_regions(save_patterns, recompute_patterns)
        for block in self._shared:
            block.configure_remat_regions(save_patterns, recompute_patterns)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        embeddings: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
    ) -> torch.Tensor:
        (block,) = self._shared
        extra = block(
            x,
            embeddings,
            attention_metadata,
            positions,
            adapter_idx=self.hybrid_idx,
        )
        return super().forward(x, positions, self.linear(extra))


class Zamba2Model(Decoder):
    state_dict_adapter_cls = Zamba2StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        shared_blocks: list[Zamba2SharedBlock.Config]
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(regions=["loss", "rope"])
        )

        @property
        def first_full_attention(self) -> Attention.Config | None:
            return self.shared_blocks[0].attention

        def build_flops_estimator(
            self,
            model: Module,
            *,
            seq_len: int,
            excluded_submodules: tuple[Module | None, ...] = (),
        ):
            """Counts every use of a shared block, not only its one copy."""
            del seq_len
            assert isinstance(model, Zamba2Model)
            per_token = active_parameter_flops_per_token(
                model, excluded_submodules=excluded_submodules
            )
            uses = [0] * len(self.shared_blocks)
            for layer in self.layers:
                if isinstance(layer, Zamba2HybridLayer.Config):
                    uses[layer.block_id] += 1
            for i, count in enumerate(uses):
                block = model.shared_blocks[str(i)]
                # Each adapter runs once, so it is not reused.
                adapters = [
                    getattr(block.feed_forward, "adapters", None),
                    *(
                        getattr(block.attention, f"{n}_adapters")
                        for n in ("q", "k", "v")
                    ),
                ]
                per_token += (count - 1) * active_parameter_flops_per_token(
                    block, excluded_submodules=adapters
                )

            def estimate(input_dict) -> int:
                positions = input_dict["positions"][~input_dict["padding_mask"]]
                return per_token * positions.numel() + sum(
                    count * block.attention.flops(positions)
                    for count, block in zip(uses, self.shared_blocks, strict=True)
                )

            return estimate

    def __init__(self, config: Config):
        super().__init__(config)
        self.shared_blocks = ModuleDict(
            {str(i): block.build() for i, block in enumerate(config.shared_blocks)}
        )
        for layer in self.layers.values():
            if isinstance(layer, Zamba2HybridLayer):
                layer.set_shared_block(self.shared_blocks[str(layer.block_id)])
        # No layer config holds an attention, so the base class found none.
        for block in config.shared_blocks:
            inner = block.attention.inner_attention
            self._attention_metadata_configs.setdefault(inner._owner, []).append(inner)
        self._tie_rope_caches()

    def parallelize(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
        local_compile: LocalCompileConfig,
        activation_remat: ActivationRematConfig | None,
        dump_folder: str,
    ) -> "Zamba2Model":
        if parallelism.tensor_parallel_degree > 1:
            raise NotImplementedError("Zamba2 has no TP sharding for the mixer.")
        if parallelism.context_parallel_degree > 1:
            raise NotImplementedError("Zamba2's Mamba scan cannot be split by CP.")
        if parallelism.pipeline_parallel_degree > 1:
            raise NotImplementedError(
                "Zamba2's shared blocks and embeddings span all layers; no PP."
            )
        return super().parallelize(
            parallelism_context=parallelism_context,
            precision=precision,
            parallelism=parallelism,
            local_compile=local_compile,
            activation_remat=activation_remat,
            dump_folder=dump_folder,
        )

    def forward_embeddings(
        self,
        h: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ):
        del padding_mask, aux_loss_denominators
        if positions is None:
            positions = torch.arange(h.shape[0], device=h.device)
        embeddings = h
        for layer in self.layers.values():
            if isinstance(layer, Zamba2HybridLayer):
                block = self.shared_blocks[str(layer.block_id)]
                metadata = (
                    None
                    if attention_metadata is None
                    else attention_metadata.get(type(block.attention.inner_attention))
                )
                h = layer(h, positions, embeddings, metadata)
            else:
                h = layer(h, positions)
        h = self._pre_lm_head_norm_and_gather(h)
        if self._skip_lm_head:
            return h
        return self.lm_head(h) if self.lm_head is not None else h
