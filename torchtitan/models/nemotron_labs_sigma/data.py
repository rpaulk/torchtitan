# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Collator that turns packed text rows into Sigma's two-stream batch.

The layout is Nemotron-Labs-Diffusion's ``[noisy || clean]``, but the noisy half
keeps its token ids (noise is added in embedding space). Each block of a
document draws one ``t`` and one reconstruction flag. With a prompt, the block
grid starts at the first supervised token, as it does when sampling.
"""

import zlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from torchtitan.components.data.collators import TextCollator
from torchtitan.components.data.dataset import TextSequence
from torchtitan.components.data.types import (
    DatasetBuildContext,
    TokenizedTrainingMicrobatch,
)
from torchtitan.components.loss import IGNORE_INDEX


class SigmaCollator(TextCollator):
    @dataclass(kw_only=True, slots=True)
    class Config(TextCollator.Config):
        block_size: int = 32
        embed_dim: int = 16
        recon_probability: float = 0.1
        self_condition_probability: float = 0.25
        seed: int = 0

    def __init__(self, config: Config, *, context: DatasetBuildContext) -> None:
        super().__init__(TextCollator.Config(), context=context)
        self.config = config
        self._num_batches = 0

    def __call__(self, rows: Sequence[TextSequence]) -> TokenizedTrainingMicrobatch:
        batch = super().__call__(rows)
        checksum = zlib.crc32(batch.input.numpy().tobytes())
        rng = np.random.default_rng([self.config.seed, self._num_batches, checksum])
        # Every rank must agree: the extra pass runs collectives under FSDP, so
        # this draw depends on the batch index alone, not on the rank's data.
        shared = np.random.default_rng([self.config.seed, self._num_batches])
        self._num_batches += 1
        self_condition = shared.random() < self.config.self_condition_probability
        return make_sigma_batch(batch, self.config, rng, bool(self_condition))


def make_sigma_batch(
    batch: TokenizedTrainingMicrobatch,
    config: SigmaCollator.Config,
    rng: np.random.Generator,
    self_condition: bool = False,
) -> TokenizedTrainingMicrobatch:
    """Build the ``[noisy || clean]`` batch from a ``[T]`` text microbatch."""
    tokens = batch.input.numpy()
    labels = batch.labels.numpy()
    positions = batch.positions.numpy()
    num_tokens = tokens.shape[0]
    supervised = labels != IGNORE_INDEX
    targets = np.where(supervised, labels, np.append(tokens[1:], 0)).astype(np.int64)

    documents = np.cumsum(positions == 0) - 1
    num_documents = int(documents[-1]) + 1
    # Position of each document's first supervised target.
    start = np.full(num_documents, np.iinfo(np.int64).max)
    np.minimum.at(start, documents[supervised], positions[supervised] + 1)
    start[(start <= 1) | (start == np.iinfo(np.int64).max)] = 0
    start = start[documents]

    block_size = config.block_size
    noisy_blocks = (positions + 1 - start) // block_size
    clean_blocks = (positions - start) // block_size
    # One draw per (document, block).
    keys = np.stack([documents, noisy_blocks], axis=1)
    _, block_index = np.unique(keys, axis=0, return_inverse=True)
    block_index = block_index.reshape(-1)
    num_blocks = int(block_index.max()) + 1
    block_time = rng.random(num_blocks).astype(np.float32)[block_index]
    reconstruct = (rng.random(num_blocks) < config.recon_probability)[block_index]
    noise = rng.standard_normal((num_tokens, config.embed_dim)).astype(np.float32)

    return TokenizedTrainingMicrobatch(
        input=torch.cat([torch.from_numpy(targets), batch.input]),
        labels=torch.full((num_tokens,), IGNORE_INDEX, dtype=torch.int64),
        positions=torch.cat([batch.positions + 1, batch.positions]),
        padding_mask=torch.cat([batch.padding_mask, batch.padding_mask]),
        loss_token_counts=torch.tensor(int(supervised.sum()), dtype=torch.int64),
        routing_token_counts=batch.routing_token_counts,
        model_kwargs={
            "blocks": torch.from_numpy(np.concatenate([noisy_blocks, clean_blocks])),
            "block_time": torch.from_numpy(block_time),
            "reconstruct": torch.from_numpy(reconstruct),
            "noise": torch.from_numpy(noise),
            "supervised": torch.from_numpy(supervised),
            "self_condition": self_condition,
        },
    )
