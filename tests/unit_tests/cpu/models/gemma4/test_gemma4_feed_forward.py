# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The batch-size guard of the native model."""

import pytest
import torch

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.gemma4 import build_model_config


def _config(flavor):
    return build_model_config(
        flavor, seq_len=128, parallelism=ParallelismConfig(), attn_backend="sdpa"
    )


@pytest.mark.parametrize("batch", [2, 3])
def test_batch_size_over_one_rejected(batch):
    model = _config("debugmodel").build()
    model.init_states()
    with pytest.raises(ValueError, match="batch size"):
        model(torch.zeros(batch, 8, dtype=torch.long))
