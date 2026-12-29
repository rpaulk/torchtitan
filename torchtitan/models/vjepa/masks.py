# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Multi-block 3D masking, following ``src/masks/multiseq_multiblock3d.py`` (MIT).

The reference's collator counts iterations in shared memory to seed the block
size; here the caller passes the iteration, so a resumed run continues the same
sequence.
"""

import math
from dataclasses import dataclass

import torch


@dataclass(kw_only=True, slots=True)
class MaskConfig:
    num_blocks: int
    spatial_scale: tuple[float, float]
    temporal_scale: tuple[float, float] = (1.0, 1.0)
    aspect_ratio: tuple[float, float] = (0.75, 1.5)
    max_temporal_keep: float = 1.0
    max_keep: int | None = None


def reference_masks() -> list[MaskConfig]:
    """The two masks of ``pretrain-256px-16f.yaml``: 8 short-range and 2 long-range blocks."""
    return [
        MaskConfig(num_blocks=8, spatial_scale=(0.15, 0.15)),
        MaskConfig(num_blocks=2, spatial_scale=(0.7, 0.7)),
    ]


def sample_masks(
    config: MaskConfig,
    *,
    batch_size: int,
    duration: int,
    height: int,
    width: int,
    iteration: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return context and target patch indices, each ``[B, K]``.

    The block size depends only on ``iteration``, so it is shared by the batch.
    ``generator`` places the blocks (the global RNG if None).
    """
    size_rng = torch.Generator().manual_seed(iteration)

    def uniform(low: float, high: float) -> float:
        return low + torch.rand(1, generator=size_rng).item() * (high - low)

    t = max(1, int(duration * uniform(*config.temporal_scale)))
    num_keep = int(height * width * uniform(*config.spatial_scale))
    ratio = uniform(*config.aspect_ratio)
    h = min(int(round(math.sqrt(num_keep * ratio))), height)
    w = min(int(round(math.sqrt(num_keep / ratio))), width)
    max_context_duration = max(1, int(duration * config.max_temporal_keep))

    def randint(high: int) -> int:
        return int(torch.randint(0, high, (1,), generator=generator))

    context, target = [], []
    while len(context) < batch_size:
        keep = torch.ones((duration, height, width), dtype=torch.int32)
        for _ in range(config.num_blocks):
            top = randint(height - h + 1)
            left = randint(width - w + 1)
            start = randint(duration - t + 1)
            block = torch.ones_like(keep)
            block[start : start + t, top : top + h, left : left + w] = 0
            block[max_context_duration:] = 0
            keep *= block
        keep = keep.flatten()
        context_ids = torch.nonzero(keep).flatten()
        if len(context_ids) == 0:
            continue
        context.append(context_ids)
        target.append(torch.nonzero(keep == 0).flatten())

    # Truncate to the shortest in the batch.
    num_context = min(len(ids) for ids in context)
    if config.max_keep is not None:
        num_context = min(num_context, config.max_keep)
    num_target = min(len(ids) for ids in target)
    return (
        torch.stack([ids[:num_context] for ids in context]),
        torch.stack([ids[:num_target] for ids in target]),
    )
