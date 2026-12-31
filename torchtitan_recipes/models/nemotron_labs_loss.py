# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The losses of both Nemotron-Labs models."""

from dataclasses import dataclass
from typing import Any

import torch

from torchtitan.components.loss import cross_entropy_loss, Loss, LossResult


class TwoStreamCrossEntropyLoss(Loss[torch.Tensor]):
    """``sum(token_weights * CE) / global_loss_token_counts``."""

    @dataclass(kw_only=True, slots=True)
    class Config(Loss.Config):
        global_vocab_size: int | None = None

    def __init__(self, config: Config):
        self.global_vocab_size = config.global_vocab_size

    def __call__(
        self,
        pred: torch.Tensor,
        labels: torch.Tensor,
        global_loss_token_counts: torch.Tensor | None = None,
        *,
        token_weights: torch.Tensor,
        is_diffusion: torch.Tensor,
        **kwargs: Any,
    ) -> LossResult:
        del kwargs
        losses = token_weights * cross_entropy_loss(
            pred, labels, global_vocab_size=self.global_vocab_size, reduction="none"
        )
        diffusion = torch.where(is_diffusion, losses, 0).sum()
        ar = torch.where(is_diffusion, 0, losses).sum()
        loss = diffusion + ar
        metrics = {
            "diffusion_loss/mean": diffusion.detach(),
            "ar_loss/mean": ar.detach(),
        }
        if global_loss_token_counts is not None:
            loss = loss / global_loss_token_counts
            metrics = {k: v / global_loss_token_counts for k, v in metrics.items()}
        return loss, metrics


class SummedTokenLoss(Loss[torch.Tensor]):
    """``sum(per_token_loss) / global_loss_token_counts``."""

    @dataclass(kw_only=True, slots=True)
    class Config(Loss.Config):
        pass

    def __init__(self, config: Config):
        del config

    def __call__(
        self,
        pred: torch.Tensor,
        labels: torch.Tensor,
        global_loss_token_counts: torch.Tensor | None = None,
        **kwargs,
    ) -> LossResult:
        del labels, kwargs
        loss = pred.sum()
        if global_loss_token_counts is not None:
            loss = loss / global_loss_token_counts
        return loss.float(), {}
