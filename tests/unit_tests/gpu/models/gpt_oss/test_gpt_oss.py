# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GPT-OSS with FlexAttention against a tiny random HF model."""

import unittest

import torch

from tests.unit_tests.cpu.models.gpt_oss.test_gpt_oss import (
    check_logits,
    hf_parity_pair,
)


@unittest.skipUnless(torch.cuda.is_available(), "FlexAttention lse needs a GPU")
class TestGptOssFlex(unittest.TestCase):
    def test_flex_logits_match_hf(self):
        hf, model, _, ids = hf_parity_pair()
        check_logits(hf.cuda(), model.cuda(), ids.cuda())


if __name__ == "__main__":
    unittest.main()
