# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mistral 3 text model: the Llama 3 decoder with a head_dim of its own."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from torchtitan.models.common.activation import BinaryActivationFn
from torchtitan.models.llama3.model import Llama3Model
from torchtitan.models.mistral4.model import Mistral4RoPE

from .state_dict_adapter import Mistral3StateDictAdapter


class Mistral3SiluGLU(BinaryActivationFn):
    """``silu(gate) * up`` in the activation dtype, as HF. SwiGLU computes in fp32."""

    @dataclass(kw_only=True, slots=True)
    class Config(BinaryActivationFn.Config):
        pass

    def __init__(self, config: Config) -> None:
        pass

    def _activation_fn(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return F.silu(gate) * up


class Mistral3RoPE(Mistral4RoPE):
    """HF Ministral3: YaRN RoPE, then llama-4 query scaling by document position."""

    @dataclass(kw_only=True, slots=True)
    class Config(Mistral4RoPE.Config):
        llama_4_scaling_beta: float = 0.0

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query, key = super().forward(query, key, positions)
        cfg = self.config
        if cfg.llama_4_scaling_beta:
            # 1 below original_max_position_embeddings.
            steps = torch.floor(
                positions.reshape(-1) / cfg.original_max_position_embeddings
            )
            scale = 1 + cfg.llama_4_scaling_beta * torch.log(1 + steps)
            query = query * scale.to(query.dtype)[:, None, None]
        return query, key


class Mistral3Model(Llama3Model):
    state_dict_adapter_cls = Mistral3StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Llama3Model.Config):
        dim: int = 5120
        vocab_size: int = 131072
