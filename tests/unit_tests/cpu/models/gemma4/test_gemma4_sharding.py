# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Declarative sharding of the native Gemma 4 port: configs only."""

import pytest
import torch

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.module import Module
from torchtitan.models.gemma4 import build_model_config, MODEL_FLAVORS

DEBUG_FLAVORS = ["debugmodel", "debugmodel_moe"]


def _config(flavor, *, attn_backend="sdpa", **parallelism):
    return build_model_config(
        flavor,
        parallelism=ParallelismConfig(**parallelism),
        attn_backend=attn_backend,
        seq_len=64,
    )


@pytest.mark.parametrize("flavor", sorted(MODEL_FLAVORS))
def test_every_stateful_module_declares_sharding(flavor):
    with torch.device("meta"):
        model = _config(flavor).build()
    for fqn, module in model.named_modules():
        states = [name for name, _ in module.named_parameters(recurse=False)]
        states += [name for name, _ in module.named_buffers(recurse=False)]
        if not states:
            continue
        assert isinstance(module, Module), fqn
        assert module._sharding_config is not None, fqn
        assert set(states) <= set(module._sharding_config.state_shardings), fqn


@pytest.mark.parametrize(
    "flavor,tp", [("e2b", 2), ("e4b", 2), ("12b", 2), ("26b_a4b", 2), ("31b", 4)]
)
def test_tp_degrees_accepted(flavor, tp):
    _config(flavor, tensor_parallel_degree=tp)


@pytest.mark.parametrize(
    "flavor,parallelism",
    [
        # Global layers have 2 KV heads: neither divisible by 4 nor 1.
        ("26b_a4b", {"tensor_parallel_degree": 4}),
        # 8 query heads.
        ("e2b", {"tensor_parallel_degree": 16}),
        ("debugmodel", {"context_parallel_degree": 2}),
        ("debugmodel", {"pipeline_parallel_degree": 2}),
        ("debugmodel_moe", {"expert_parallel_degree": 2}),
    ],
)
def test_unsupported_parallelism_rejected(flavor, parallelism):
    with pytest.raises(ValueError):
        _config(flavor, **parallelism)
