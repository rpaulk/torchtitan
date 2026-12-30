# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mistral Large 3 text model.

Released in Mistral's own format only; transformers has no class for it. The text
model is the computation of HF ``Mistral4ForCausalLM`` (DeepSeek-V3 decoder with
llama-4 query scaling) with dense first layers, YaRN RoPE without magnitude
correction and no YaRN factor on the softmax scale, which is what vLLM's
``MistralLarge3ForCausalLM`` runs. Every module is the Mistral 4 port's; only the
config and the checkpoint layout differ.
"""

from dataclasses import dataclass

from torchtitan.models.mistral4.model import Mistral4Model

from .state_dict_adapter import MistralLarge3StateDictAdapter


class MistralLarge3Model(Mistral4Model):
    state_dict_adapter_cls = MistralLarge3StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Mistral4Model.Config):
        pass
