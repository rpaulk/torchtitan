# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The V-JEPA trainer: the standard trainer plus the teacher update."""

import math
from dataclasses import dataclass, field
from functools import partial

import torch

from torchtitan.components.optim.lr_scheduler import HostLambdaLR, LRSchedulersContainer
from torchtitan.components.optim.optimizer import OptimizersContainer
from torchtitan.distributed.activation_remat import (
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.trainer import Trainer
from torchtitan.training_engine import TrainingEngine
from .data import NullTokenizer


def warmup_cosine(
    last_epoch: int,
    *,
    warmup_steps: int,
    total_steps: int,
    start: float,
    final: float,
) -> float:
    # The reference steps its schedule before the optimizer, so the first
    # update already uses step 1.
    step = last_epoch + 1
    if step < warmup_steps:
        return start + step / max(1, warmup_steps) * (1.0 - start)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return max(
        final, final + (1.0 - final) * 0.5 * (1.0 + math.cos(math.pi * progress))
    )


class WarmupCosineLR(LRSchedulersContainer):
    """``WarmupCosineSchedule`` of the reference: warmup from a nonzero LR."""

    @dataclass(kw_only=True, slots=True)
    class Config(LRSchedulersContainer.Config):
        start_lr_factor: float = 1e-4 / 5.25e-4
        """Warmup start as a fraction of the optimizer LR."""
        final_lr_factor: float = 1.0
        """Cosine end as a fraction of the optimizer LR. 1 holds the LR."""

    def __init__(
        self,
        config: Config,
        *,
        optimizers: OptimizersContainer,
        training_steps: int,
    ) -> None:
        lr_lambda = partial(
            warmup_cosine,
            warmup_steps=config.warmup_steps,
            total_steps=config.total_steps or training_steps,
            start=config.start_lr_factor,
            final=config.final_lr_factor,
        )
        self.schedulers = [HostLambdaLR(opt, lr_lambda) for opt in optimizers]


class VJepaTrainingEngine(TrainingEngine):
    def optim_step(self) -> torch.Tensor:
        """Update the encoder and predictor, then move the teacher."""
        grad_norm = super().optim_step()
        # pyrefly: ignore [missing-attribute]
        start, end = self.config.ema_momentum
        progress = (self.num_completed_steps - 1) / self.config.training.steps
        # pyrefly: ignore [not-callable]
        self.model_parts[0].update_teacher(start + (end - start) * progress)
        return grad_norm


class VJepaTrainer(Trainer):
    engine_cls = VJepaTrainingEngine

    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        tokenizer: NullTokenizer.Config = field(  # pyrefly: ignore [bad-override]
            default_factory=NullTokenizer.Config
        )
        ema_momentum: tuple[float, float] = (0.99925, 0.99925)
        """Teacher momentum at the first and last step, linear in between."""

        def __post_init__(self) -> None:
            Trainer.Config.__post_init__(self)
            parallelism = self.parallelism
            if (
                parallelism.tensor_parallel_degree > 1
                or parallelism.context_parallel_degree > 1
                or parallelism.pipeline_parallel_degree > 1
                or parallelism.expert_parallel_degree > 1
            ):
                raise ValueError("V-JEPA supports data parallelism (FSDP) only.")
            if self.precision.param_dtype != "float32":
                raise ValueError(
                    "V-JEPA needs precision.param_dtype='float32': the teacher moves "
                    "by 0.00075 of the difference per step, which bfloat16 rounds "
                    "away. Set the compute precision with model.compute_dtype."
                )
            # The model declares no save regions and checkpoints whole blocks,
            # which is what these two policies mean for it.
            if self.activation_remat not in (
                None,
                DefaultActivationRematConfig(),
                FullActivationRematConfig(),
            ):
                raise ValueError(
                    "V-JEPA supports activation_remat=None, "
                    "DefaultActivationRematConfig() or FullActivationRematConfig()."
                )
            if any(not 0.0 <= m <= 1.0 for m in self.ema_momentum):
                raise ValueError("ema_momentum must be in [0, 1].")
