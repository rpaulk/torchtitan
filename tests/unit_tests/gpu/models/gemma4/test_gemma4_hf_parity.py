# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""bf16 bitwise parity with HF on the GPU; the test bodies are the CPU tests'."""

import pytest
import torch

from tests.unit_tests.cpu.models.gemma4 import test_gemma4_hf_parity as cpu


@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel_moe"])
def test_norms_match_hf_bitwise_bf16(flavor):
    """torch's GPU rms_norm kernel rounds differently from HF's formula in a few values per million."""
    cpu.test_norms_match_hf_bitwise_bf16(flavor, "cuda")


def test_rope_matches_hf_bitwise_bf16():
    cpu.test_rope_matches_hf_bitwise_bf16("cuda")


@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel_moe"])
@pytest.mark.parametrize("seq", [6, 40])
def test_bf16_logits_match_hf_bitwise(flavor, seq):
    torch.manual_seed(0)
    cpu.test_bf16_logits_match_hf_bitwise(flavor, "cuda", seq)
