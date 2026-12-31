# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Nemotron-Labs backward passes; FlexAttention has no CPU backward."""

import unittest

import torch
import torch.nn.functional as F
from torchtitan.models.nemotron_labs_diffusion.model import dual_stream_mask

from tests.unit_tests.cpu.models.nemotron_labs.tiny_models import (
    BLOCK,
    diffusion_pair,
    DIFFUSION_PATH,
    SEQ,
    sigma_pair,
    SIGMA_PATH,
    VOCAB,
)


@unittest.skipUnless(torch.cuda.is_available(), "flex backward needs a GPU")
class TestNemotronLabsBackward(unittest.TestCase):
    @unittest.skipUnless(DIFFUSION_PATH, "NEMOTRON_LABS_DIFFUSION_HF_PATH is not set")
    def test_diffusion_backward(self):
        _, model, _ = diffusion_pair("block_diff", "diffusion")
        model.cuda()
        ids = torch.randint(2, VOCAB, (SEQ,), device="cuda")
        positions = torch.arange(SEQ, device="cuda").repeat(2)
        metadata = model._get_attention_metadata(positions)
        logits = model(torch.cat([ids, ids]), positions, metadata)
        F.cross_entropy(logits, torch.cat([ids, ids])).backward()
        self.assertTrue(
            all(
                p.grad is not None and p.grad.isfinite().all()
                for p in model.parameters()
            )
        )

    @unittest.skipUnless(SIGMA_PATH, "NEMOTRON_LABS_SIGMA_HF_PATH is not set")
    def test_sigma_gradients_and_frozen_parameters(self):
        _, model, _, tokens, positions, metadata = sigma_pair()
        model.cuda()
        positions = positions.cuda()
        metadata = {
            key: dual_stream_mask(positions, positions // BLOCK, block_size=128)
            for key in metadata
        }
        reconstruct = torch.arange(SEQ, device="cuda") < SEQ // 2
        loss = model(
            torch.cat([tokens[1:], tokens[:SEQ]]).cuda(),
            positions,
            metadata,
            block_time=torch.full((SEQ,), 0.3, device="cuda"),
            reconstruct=reconstruct,
            noise=torch.randn(SEQ, 16, device="cuda"),
            supervised=torch.ones(SEQ, dtype=torch.bool, device="cuda"),
            self_condition=True,
        )
        loss.sum().backward()
        frozen = ("diffusion.embedding", "diffusion.increments", "diffusion.endpoints")
        for name, p in model.named_parameters():
            if name in frozen:
                self.assertIsNone(p.grad, name)
            else:
                self.assertTrue(p.grad is not None and p.grad.isfinite().all(), name)


if __name__ == "__main__":
    unittest.main()
