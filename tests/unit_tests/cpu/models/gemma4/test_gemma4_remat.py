# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Selective activation remat policies give the gradients of no remat, bit for bit."""

import pytest
import torch

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import (
    ActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.models.gemma4 import build_model_config

_POLICIES = {
    "full": FullActivationRematConfig,
    "save_all": lambda: ActivationRematConfig(save_regions=["*"]),
    "save_attention": lambda: ActivationRematConfig(save_regions=["attention.*"]),
    "save_linears": lambda: ActivationRematConfig(save_regions=["*.linear"]),
}


def _grads(flavor, remat):
    torch.manual_seed(0)
    config = build_model_config(
        flavor, parallelism=ParallelismConfig(), attn_backend="sdpa", seq_len=64
    )
    model = config.build()
    model.init_states()
    if remat is not None:
        remat.apply(model, block_container_fqns=model._remat_block_container_fqns())
    tokens = torch.randint(0, 2048, (48,), generator=torch.Generator().manual_seed(1))
    positions = torch.cat([torch.arange(20), torch.arange(28)])
    logits = model(tokens, positions)
    torch.nn.functional.cross_entropy(logits.float(), tokens.roll(-1)).backward()
    return {n: p.grad for n, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("policy", sorted(_POLICIES))
@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel_moe"])
def test_remat_policy_matches_no_remat(flavor, policy):
    reference = _grads(flavor, None)
    grads = _grads(flavor, _POLICIES[policy]())
    assert grads.keys() == reference.keys()
    for name, grad in reference.items():
        assert torch.equal(grads[name], grad), name
