# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF SmolLM3 <-> TorchTitan names: the same tensors and Q/K layout as Llama 3."""

from torchtitan.models.llama3.state_dict_adapter import Llama3StateDictAdapter


class SmolLM3StateDictAdapter(Llama3StateDictAdapter):
    """HF SmolLM3 names its weights exactly as HF Llama does."""
