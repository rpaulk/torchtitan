# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The V-JEPA prediction loss and feature-collapse monitors."""

from dataclasses import dataclass

import torch

from torchtitan.components.loss import Loss, LossResult

from .model import VJepa2Output


def _feature_std(features: list[torch.Tensor]) -> torch.Tensor:
    """Std of each feature over all patches of the batch, averaged over features and masks."""
    return torch.stack(
        [f.detach().float().flatten(0, 1).std(dim=0).mean() for f in features]
    ).mean()


class VJepaLoss(Loss[VJepa2Output]):
    """``mean(|pred - target| ** e) / e`` per mask, averaged over masks.

    Scaled by the local share of the global batch, so the sum over ranks and
    accumulation steps is the mean, as DDP gradient averaging gives the reference.
    ``global_loss_token_counts`` counts clips.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Loss.Config):
        loss_exp: float = 1.0

    def __init__(self, config: Config) -> None:
        self.config = config

    def __call__(
        self,
        pred: VJepa2Output,
        labels: torch.Tensor | None = None,
        global_loss_token_counts: torch.Tensor | None = None,
        **loss_inputs,
    ) -> LossResult:
        exp = self.config.loss_exp
        per_mask = [
            torch.mean(torch.abs(z - h) ** exp) / exp
            for z, h in zip(pred.preds, pred.targets, strict=True)
        ]
        batch = pred.preds[0].shape[0]
        share = (
            1.0
            if global_loss_token_counts is None
            else batch / global_loss_token_counts
        )
        loss = sum(per_mask) / len(per_mask) * share
        metrics = {
            "vjepa/pred_std_mean": _feature_std(pred.preds) * share,
            "vjepa/target_std_mean": _feature_std(pred.targets) * share,
            "vjepa/context_std_mean": _feature_std(pred.context) * share,
        }
        # pyrefly: ignore [bad-return]
        return loss, metrics
