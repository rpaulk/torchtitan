# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The multimodal model on the training path: FLOPs estimate, remat containers, preprocess_inputs."""

from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.gemma4.multimodal import build_multimodal_config, ENCODERS

from .test_gemma4_mm_model import _document, _tiny_pair

pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def context():
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=1)
    with patch("torchtitan.distributed.parallelism_context.device_type", "cpu"):
        ctx = ParallelismContext(
            dp_replicate=1,
            dp_shard=1,
            cp=1,
            tp=1,
            pp=1,
            ep=1,
            world_size=1,
            enable_sequence_parallel=False,
        )
        ctx.build_mesh()
    yield ctx
    dist.destroy_process_group()


def _batch(kind):
    tokens, media = _document(kind, 0)
    length = tokens.shape[0]
    return {
        "input": tokens,
        "labels": tokens.roll(-1),
        "positions": torch.arange(length),
        "padding_mask": torch.zeros(length, dtype=torch.bool),
        **media,
    }


@pytest.mark.parametrize("flavor", sorted(ENCODERS))
def test_released_remat_containers_exist(flavor):
    with torch.device("meta"):
        model = build_multimodal_config(flavor, seq_len=256).build()
    containers = model._remat_block_container_fqns()
    assert containers[-1] == "layers"
    for fqn in containers:
        assert len(model.get_submodule(fqn)) > 0, fqn
    has_tower = flavor != "12b"
    assert ("vision_encoder.encoder.layers" in containers) == has_tower


@pytest.mark.parametrize("flavor", sorted(ENCODERS))
def test_released_flops_estimator_builds(flavor):
    config = build_multimodal_config(flavor, seq_len=256)
    with torch.device("meta"):
        model = config.build()
    estimate = config.build_flops_estimator(model, seq_len=256)
    length = 64
    text = {
        "input": torch.full((length,), 5),
        "positions": torch.arange(length),
        "padding_mask": torch.zeros(length, dtype=torch.bool),
    }
    assert estimate(text) > 0


@pytest.mark.parametrize("kind", ["edge", "bidirectional", "unified"])
def test_media_adds_flops_and_padding_does_not(kind):
    model, _ = _tiny_pair(kind)
    estimate = model.config.build_flops_estimator(model, seq_len=64)
    batch = _batch(kind)
    text_only = {k: batch[k] for k in ("input", "labels", "positions", "padding_mask")}
    with_media = estimate(batch)
    assert with_media > estimate(text_only)
    # A fully padded extra image (positions -1) costs nothing.
    pixels, ids = batch["pixel_values"], batch["image_position_ids"]
    padded = dict(
        batch,
        pixel_values=torch.cat([pixels, torch.zeros_like(pixels)]),
        image_position_ids=torch.cat([ids, torch.full_like(ids, -1)]),
    )
    assert estimate(padded) == with_media


@pytest.mark.parametrize("kind", ["edge", "bidirectional", "unified"])
def test_train_step_with_remat(context, kind):
    """preprocess_inputs, then a remat forward and backward reach every encoder weight."""
    model, _ = _tiny_pair(kind)
    FullActivationRematConfig().apply(
        model, block_container_fqns=model._remat_block_container_fqns()
    )
    with context.activate_spmd():
        inputs, labels, kwargs, _ = model.preprocess_inputs(
            _batch(kind), parallelism_context=context, parallelism=ParallelismConfig()
        )
    logits = model(inputs, **kwargs)
    torch.nn.functional.cross_entropy(logits.float(), labels).backward()
    for name, p in model.named_parameters():
        if name.startswith(("vision_", "audio_")):
            assert p.grad is not None and p.grad.abs().sum() > 0, name
