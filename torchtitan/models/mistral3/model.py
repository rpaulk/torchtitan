# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mistral 3 text model: the Llama 3 decoder with a head_dim of its own."""

from dataclasses import dataclass

from torchtitan.models.llama3.model import Llama3Model

from .state_dict_adapter import Mistral3StateDictAdapter


class Mistral3Model(Llama3Model):
    state_dict_adapter_cls = Mistral3StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Llama3Model.Config):
        dim: int = 5120
        vocab_size: int = 131072
