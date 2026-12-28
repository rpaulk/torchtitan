# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF Granite <-> TorchTitan names: identical to Llama 3's."""

from torchtitan.models.llama3.state_dict_adapter import Llama3StateDictAdapter


class GraniteStateDictAdapter(Llama3StateDictAdapter):
    pass
