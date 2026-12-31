# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Collator that turns packed text rows into the two-stream diffusion batch.

The output has ``2T`` tokens, noisy stream first:

- clean half: the rows as they are (next-token labels);
- noisy half: the token *after* each row position, masked at random. Its label is
  the unmasked token and its position is one higher, so the masked sequence
  covers every predicted token of a document, the end token included.

Masking follows the checkpoint's ``forward_process``: each document draws
``t ~ U(0, 1)``, every supervised token is masked with probability
``p = (1 - eps) t + eps``, and its loss is weighted by ``1 / p``. Tokens whose
next-token label is ignored (SFT prompts) are never masked.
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


class DiffusionCollator(TextCollator):
    @dataclass(kw_only=True, slots=True)
    class Config(TextCollator.Config):
        mask_token_id: int = 100
        diffusion_weight: float = 1.0
        """Weight of the masked-token loss (``dlm_loss_weight``, alpha)."""
        ar_weight: float = 1.0
        """Weight of the next-token loss (``ar_loss_weight``)."""
        eps: float = 1e-3
        seed: int = 0

    def __init__(self, config: Config, *, context: DatasetBuildContext) -> None:
        super().__init__(TextCollator.Config(), context=context)
        self.config = config
        self._num_batches = 0

    def __call__(self, rows: Sequence[TextSequence]) -> TokenizedTrainingMicrobatch:
        batch = super().__call__(rows)
        checksum = zlib.crc32(batch.input.numpy().tobytes())
        rng = np.random.default_rng([self.config.seed, self._num_batches, checksum])
        self._num_batches += 1
        return make_two_stream_batch(batch, self.config, rng)


def make_two_stream_batch(
    batch: TokenizedTrainingMicrobatch,
    config: DiffusionCollator.Config,
    rng: np.random.Generator,
) -> TokenizedTrainingMicrobatch:
    """Build the ``[noisy || clean]`` batch from a ``[T]`` text microbatch."""
    tokens = batch.input.numpy()
    labels = batch.labels.numpy()
    positions = batch.positions.numpy()
    num_tokens = tokens.shape[0]
    supervised = labels != IGNORE_INDEX

    # An unsupervised position holds the next input token of its document.
    following = np.append(tokens[1:], 0)
    noisy = np.where(supervised, labels, following).astype(np.int64)

    documents = np.cumsum(positions == 0) - 1
    num_documents = int(documents[-1]) + 1
    p_mask = (1 - config.eps) * rng.random(num_documents) + config.eps
    p_mask = p_mask[documents]
    masked = supervised & (rng.random(num_tokens) < p_mask)
    noisy[masked] = config.mask_token_id

    diffusion_labels = np.where(masked, labels, IGNORE_INDEX)
    weights = np.concatenate(
        [
            np.where(masked, config.diffusion_weight / p_mask, 0.0),
            np.where(supervised, config.ar_weight, 0.0),
        ]
    ).astype(np.float32)
    is_diffusion = np.arange(2 * num_tokens) < num_tokens
    # The reference normalizes by the masked tokens plus ar_weight * sequence
    # length (of the supervised part here).
    count = int(masked.sum()) + int(config.ar_weight * supervised.sum())

    return TokenizedTrainingMicrobatch(
        input=torch.cat([torch.from_numpy(noisy), batch.input]),
        labels=torch.cat([torch.from_numpy(diffusion_labels), batch.labels]),
        positions=torch.cat([batch.positions + 1, batch.positions]),
        padding_mask=torch.cat([batch.padding_mask, batch.padding_mask]),
        loss_token_counts=torch.tensor(count, dtype=torch.int64),
        routing_token_counts=batch.routing_token_counts,
        model_kwargs={
            "loss_kwargs": {
                "token_weights": torch.from_numpy(weights),
                "is_diffusion": torch.from_numpy(is_diffusion),
            }
        },
    )
