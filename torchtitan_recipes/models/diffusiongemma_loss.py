# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Loss and collator of the DiffusionGemma SFT objective.

See ``torchtitan.models.diffusion_gemma.objective``.
"""

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from torchtitan.components.data.collators import TextCollator
from torchtitan.components.data.types import TokenizedTrainingMicrobatch
from torchtitan.components.loss import IGNORE_INDEX, Loss


class DiffusionGemmaLoss(Loss):
    """Mean encoder cross-entropy + mean canvas cross-entropy, averaged over conversations.

    ``global_loss_token_counts`` counts conversations (``DiffusionCollator``).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Loss.Config):
        canvas_length: int = 256

    def __init__(self, config: Config):
        self.canvas_length = config.canvas_length

    def __call__(
        self,
        pred: torch.Tensor,
        labels: torch.Tensor,
        global_loss_token_counts: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del kwargs
        pred = pred.reshape(-1, pred.shape[-1]).float()
        labels = labels.reshape(-1)
        split = labels.shape[0] - self.canvas_length
        means = []
        for logits, target in (
            (pred[:split], labels[:split]),
            (pred[split:], labels[split:]),
        ):
            total = F.cross_entropy(
                logits, target, ignore_index=IGNORE_INDEX, reduction="sum"
            )
            means.append(total / (target != IGNORE_INDEX).sum().clamp(min=1))
        count = 1 if global_loss_token_counts is None else global_loss_token_counts
        ar, diffusion = means[0] / count, means[1] / count
        metrics = {
            "ar_loss/mean": ar.detach(),
            "diffusion_loss/mean": diffusion.detach(),
        }
        return ar + diffusion, metrics


class DiffusionCollator(TextCollator):
    """One conversation per microbatch, counted as one loss unit."""

    @dataclass(kw_only=True, slots=True)
    class Config(TextCollator.Config):
        pass

    def __call__(self, rows) -> TokenizedTrainingMicrobatch:
        batch = super().__call__(rows)
        batch.loss_token_counts = torch.ones_like(batch.loss_token_counts)
        return batch
