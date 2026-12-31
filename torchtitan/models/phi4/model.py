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

from torchtitan.models.llama3.model import Llama3Model
from .state_dict_adapter import Phi4StateDictAdapter


class Phi4Model(Llama3Model):
    state_dict_adapter_cls = Phi4StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Llama3Model.Config):
        dim: int = 5120
        vocab_size: int = 100352
