# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Nemotron 3 (HF ``NemotronHForCausalLM``): Mamba-2 + attention + MLP or MoE layers.

Each layer is ``x + mixer(norm(x))`` with exactly one mixer. Mamba-2 and attention mixers live in
``layer.attention``, MLP and MoE in ``layer.feed_forward``. Attention uses no positional encoding. No embedding
scaling, final ``norm``, untied ``lm_head``.

3 Super, 3 Ultra and 3.5 add a multi-token-prediction (MTP) head, ``mtp``. Its weights are built so that checkpoints load and
round-trip, but ``forward`` does not run it: MTP training is not supported.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

import spmd_types as spmd
import torch
import torch_remat as remat

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.base.model import FlopsEstimator
from torchtitan.models.base.module import Module, ModuleList
from torchtitan.models.common.attention import Attention, AttentionMetadataMap
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm
from .config import ATTENTION, MAMBA, MLP, MOE
from .moe import NemotronMoE
from .state_dict_adapter import Nemotron3StateDictAdapter


class NemotronBlock(TransformerBlock):
    """``x + mixer(norm(x))``. Exactly one of ``attention`` / ``feed_forward`` is set."""

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        block_type: Literal["mamba", "attention", "mlp", "moe"]
        norm: RMSNorm.Config
        # pyrefly: ignore [bad-override]
        attention: Attention.Config | None = None
        # pyrefly: ignore [bad-override]
        feed_forward: FeedForward.Config | None = None
        # pyrefly: ignore [bad-override]
        attention_norm: Module.Config | None = None  # unused: one norm per block
        # pyrefly: ignore [bad-override]
        ffn_norm: Module.Config | None = None

        def __post_init__(self) -> None:
            if self.block_type not in (MAMBA, ATTENTION, MLP, MOE):
                raise ValueError(f"unknown block_type {self.block_type!r}")
            is_mixer = self.block_type in (MAMBA, ATTENTION)
            if is_mixer != (self.attention is not None) or is_mixer == (
                self.feed_forward is not None
            ):
                raise ValueError(f"{self.block_type} block needs the matching mixer")

    def __init__(self, config: Config):
        super().__init__()
        self.block_type = config.block_type
        self.norm = config.norm.build()
        # pyrefly: ignore [bad-assignment]
        self.attention = None if config.attention is None else config.attention.build()
        self.feed_forward = (
            # pyrefly: ignore [bad-assignment]
            None
            if config.feed_forward is None
            else config.feed_forward.build()
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata: Any,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del padding_mask, aux_loss_denominator
        h = self.norm(x)
        if self.block_type == MAMBA:
            out = self.attention(h, attention_metadata)
        elif self.block_type == ATTENTION:
            out = self.attention(h, attention_metadata, positions)
        else:
            out = self.feed_forward(h)
        remat.recompute_needs_tensor(out)
        return x + out


class NemotronMTP(Module):
    """Weights of the one-step MTP head (``mtp.layers.*`` in the release). Not run by the model."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        enorm: RMSNorm.Config
        hnorm: RMSNorm.Config
        eh_proj: Linear.Config
        layers: list[NemotronBlock.Config]
        final_layernorm: RMSNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        self.enorm = config.enorm.build()
        self.hnorm = config.hnorm.build()
        self.eh_proj = config.eh_proj.build()
        self.layers = ModuleList(layer.build() for layer in config.layers)
        self.final_layernorm = config.final_layernorm.build()


def _inactive_expert_params(model: torch.nn.Module) -> Fraction:
    """Expert parameters that a token does not use (all but top_k of the experts)."""
    return sum(
        (
            p.numel() * (1 - Fraction(module.top_k, module.num_experts))
            for module in model.modules()
            if isinstance(module, NemotronMoE)
            for p in module.experts.parameters()
        ),
        Fraction(0),
    )


class Nemotron3Model(Decoder):
    state_dict_adapter_cls = Nemotron3StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        layers: list[NemotronBlock.Config]  # pyrefly: ignore [bad-override]
        mtp: NemotronMTP.Config | None = None

        @property
        def first_full_attention(self) -> Attention.Config | None:
            return next(
                (
                    layer.attention
                    for layer in self.layers
                    if layer.attention is not None
                    and layer.attention.inner_attention.is_full_attention
                ),
                None,
            )

        def get_parameter_counts(self, model: Module) -> tuple[int, int]:
            total = sum(p.numel() for p in model.parameters())
            return total, int(total - _inactive_expert_params(model))

        def build_flops_estimator(
            self,
            model: Module,
            *,
            seq_len: int,
            excluded_submodules: tuple[Module | None, ...] = (),
        ) -> FlopsEstimator:
            # The MTP head is not run, so neither its weights nor its attention count.
            mtp = model.mtp
            base = Decoder.Config.build_flops_estimator(
                dataclasses.replace(self, mtp=None),
                model,
                seq_len=seq_len,
                # pyrefly: ignore [bad-argument-type]
                excluded_submodules=(*excluded_submodules, mtp),
            )
            # The common code only discounts its own MoE class.
            inactive = _inactive_expert_params(model)
            if mtp is not None:
                # pyrefly: ignore [bad-argument-type]
                inactive -= _inactive_expert_params(mtp)
            inactive_flops_per_token = int(6 * inactive)

            def estimate(input_dict: Mapping[str, Any]) -> int:
                num_tokens = int((~input_dict["padding_mask"]).sum())
                return base(input_dict) - inactive_flops_per_token * num_tokens

            return estimate

    def __init__(self, config: Config):
        super().__init__(config)
        self.mtp = None if config.mtp is None else config.mtp.build()

    def forward_embeddings(
        self,
        h: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ):
        """As ``Decoder.forward_embeddings``, but MLP and MoE layers have no ``attention``."""
        del aux_loss_denominators
        for layer in self.layers.values():
            metadata = None
            if attention_metadata is not None and layer.attention is not None:
                metadata = attention_metadata.get(type(layer.attention.inner_attention))
            h = layer(h, metadata, positions, padding_mask=padding_mask)
        h = self._pre_lm_head_norm_and_gather(h)
        if self._skip_lm_head:
            return h
        with spmd.no_typecheck():
            return self.lm_head(h) if self.lm_head is not None else h

    def parallelize(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
        local_compile: LocalCompileConfig,
        activation_remat: ActivationRematConfig | None,
        dump_folder: str,
    ) -> "Nemotron3Model":
        check_parallelism(parallelism)
        return super().parallelize(
            parallelism_context=parallelism_context,
            precision=precision,
            parallelism=parallelism,
            local_compile=local_compile,
            activation_remat=activation_remat,
            dump_folder=dump_folder,
        )


def check_parallelism(parallelism: ParallelismConfig) -> None:
    for name in ("tensor", "expert", "context"):
        if getattr(parallelism, f"{name}_parallel_degree") > 1:
            raise NotImplementedError(
                f"Nemotron 3 does not support {name} parallelism yet. Use FSDP."
            )
