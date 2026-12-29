# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Phi-4: HF ``phi3`` architecture, which computes what Llama 3's decoder does.

It differs from Llama 3 in how the checkpoint stores weights (fused q/k/v and
gate/up projections), handled by the state dict adapter. Phi-4-mini also has a
partial LongRoPE (``rope.py``).
"""

from dataclasses import dataclass

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.llama3.model import Llama3Model
from .rope import LongRoPE
from .state_dict_adapter import Phi4StateDictAdapter


class Phi4Model(Llama3Model):
    state_dict_adapter_cls = Phi4StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Llama3Model.Config):
        dim: int = 5120
        vocab_size: int = 100352

    def parallelize(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
        local_compile: LocalCompileConfig,
        activation_remat: ActivationRematConfig | None,
        dump_folder: str,
    ) -> "Phi4Model":
        rope = next(iter(self.layers.values())).attention.rope
        if parallelism.context_parallel_degree > 1 and (
            isinstance(rope.config, LongRoPE.Config) and rope.config.uses_long_factor
        ):
            # Each rank would pick short or long frequencies from its own positions.
            raise NotImplementedError("Phi-4 long-context LongRoPE has no CP yet.")
        return super().parallelize(
            parallelism_context=parallelism_context,
            precision=precision,
            parallelism=parallelism,
            local_compile=local_compile,
            activation_remat=activation_remat,
            dump_folder=dump_folder,
        )
