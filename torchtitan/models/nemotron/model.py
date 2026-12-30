# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Dense Nemotron (HF ``NemotronForCausalLM``), the architecture of Luciole 1B and 23B.

Llama 3's decoder layer with three differences: LayerNorm with a bias and a
weight stored as ``gamma - 1``, a partial RoPE (``phi4.rope.LongRoPE`` with unit
factors), and a squared-ReLU MLP.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.decoder import TransformerBlock
from torchtitan.models.common.nn_modules import LayerNorm
from torchtitan.models.llama3.model import Llama3Model, Llama3TransformerBlock
from .state_dict_adapter import NemotronStateDictAdapter


class LayerNorm1P(LayerNorm):
    """LayerNorm whose scale is ``weight + 1``, as the checkpoints store it."""

    @dataclass(kw_only=True, slots=True)
    class Config(LayerNorm.Config):
        pass

    # pyrefly: ignore[bad-param-name-override]
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            input, self.normalized_shape, self.weight + 1.0, self.bias, self.eps
        )


class NemotronTransformerBlock(Llama3TransformerBlock):
    """Llama 3's block and forward, with Nemotron's MLP."""

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        pass

    def __init__(self, config: Config):
        TransformerBlock.__init__(self)
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()


class NemotronModel(Llama3Model):
    state_dict_adapter_cls = NemotronStateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Llama3Model.Config):
        dim: int = 6144
        vocab_size: int = 128000

    def parallelize(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
        local_compile: LocalCompileConfig,
        activation_remat: ActivationRematConfig | None,
        dump_folder: str,
    ) -> NemotronModel:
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
                f"Nemotron does not support {name} parallelism yet. Use FSDP."
            )
