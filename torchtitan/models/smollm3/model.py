# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SmolLM3: Llama 3's decoder in which every Nth layer has no positional encoding.

The blocks are Llama 3's; which layers use RoPE, and which of the others use a
sliding window, is decided per layer in ``flavors.py``.
"""

from dataclasses import dataclass

from torchtitan.models.llama3.model import Llama3Model


class SmolLM3Model(Llama3Model):
    # HF names its weights and lays out Q/K exactly as HF Llama does, so the
    # inherited Llama3StateDictAdapter applies.

    @dataclass(kw_only=True, slots=True)
    class Config(Llama3Model.Config):
        dim: int = 2048
        vocab_size: int = 128256
