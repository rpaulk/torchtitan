# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Embedding lookups skip the padding token's gradient, as in HF (padding_idx=0)."""

import pytest
import torch

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.gemma4 import build_model_config


@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel_moe"])
def test_pad_row_gets_no_gradient(flavor):
    config = build_model_config(
        flavor, seq_len=16, parallelism=ParallelismConfig(), attn_backend="sdpa"
    )
    model = config.build()
    model.init_states()
    tokens = torch.tensor([2, 0, 5, 7, 0, 3, 9, 1])
    model(tokens).float().square().sum().backward()

    # The main table is also the output layer, so its row 0 still gets gradient
    # from the logits (as in HF); only the lookup must skip it.
    assert model.tok_embeddings.padding_idx == 0
    if model.ple is not None:
        table = model.ple.tok_embeddings_per_layer.weight
        assert table.grad[0].abs().sum() == 0
        assert table.grad[5].abs().sum() > 0


def test_fresh_embedding_init_matches_hf():
    """HF initializes both tables with std=initializer_range and a zero pad row."""
    model = build_model_config(
        "debugmodel", seq_len=16, parallelism=ParallelismConfig(), attn_backend="sdpa"
    ).build()
    model.init_states()
    for table in (model.tok_embeddings, model.ple.tok_embeddings_per_layer):
        assert table.weight[0].abs().sum() == 0
        assert table.weight[1:].std().item() == pytest.approx(0.02, rel=0.1)
