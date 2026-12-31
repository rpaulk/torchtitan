# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Gemma4MoE vs a per-expert loop on the GPU; the test body is the CPU test's."""

import pytest
import torch

from tests.unit_tests.cpu.models.gemma4 import test_gemma4_moe as cpu


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tokens", [1, 3, 200])
def test_matches_per_expert_loop(tokens, dtype):
    cpu.test_matches_per_expert_loop("cuda", tokens, dtype)
