# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The DiffusionGemma supervised fine-tuning objective.

It is ``DiffusionGemmaSFTTrainer.compute_loss`` (model_prediction_type="mean") of TRL's
``examples/sft_diffusion_gemma/sft_diffusion_gemma.py``; transformers ships no training loss:

1. one ``canvas_length`` block of the final assistant response is picked at random; the canvas sees
   the prompt and the response blocks before it, the encoder reads the whole conversation;
2. the clean canvas (EOS past the end of the response) has each token replaced by a uniform random
   one with probability ``t ~ U(eps, 1 - eps)``;
3. with probability 0.5 the decoder is conditioned on the logits of a first pass without gradients;
4. loss = mean cross-entropy over all canvas positions + mean autoregressive cross-entropy of the
   encoder over the conversation.

The random draws are made in TRL's order, so both agree for the same generator state. Under data
parallelism each rank draws from its own generator (``rank_generator``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from torchtitan.components.data.collators import TextCollator
from torchtitan.components.data.types import TokenizedTrainingMicrobatch
from torchtitan.components.loss import IGNORE_INDEX, Loss

_EPS = 1e-4
_SELF_CONDITIONING_P = 0.5


@dataclass(frozen=True, slots=True)
class DiffusionBatch:
    tokens: torch.Tensor
    """``[T + 1]``: the conversation, then padding."""
    labels: torch.Tensor
    """``[T + 1 + canvas]``: the encoder's next tokens, then the clean canvas."""
    canvas_ids: torch.Tensor
    """``[canvas]``: the corrupted canvas."""
    cutoff: int
    """Tokens of the conversation the canvas may see."""
    length: int
    """Tokens of the conversation."""
    self_conditioning: torch.Tensor


def rank_generator(device: torch.device) -> torch.Generator | None:
    """A per-rank generator: the trainer seeds all data-parallel ranks alike. None (the default
    generator) without data parallelism. Its state is not checkpointed."""
    if not torch.distributed.is_initialized() or torch.distributed.get_world_size() == 1:
        return None
    seed = torch.initial_seed() + 1 + torch.distributed.get_rank()
    return torch.Generator(device=device).manual_seed(seed % (2**63))


def diffusion_batch(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    positions: torch.Tensor,
    padding_mask: torch.Tensor,
    *,
    canvas_length: int,
    vocab_size: int,
    eos_token_id: int,
    generator: torch.Generator | None = None,
) -> DiffusionBatch:
    """From next-token ``input_ids``/``labels`` of one conversation (labels on the response)."""
    input_ids, labels = input_ids.reshape(-1), labels.reshape(-1)
    real = ~padding_mask.reshape(-1).bool()
    n = int(real.sum())
    if n == 0 or int((positions.reshape(-1)[real] == 0).sum()) != 1:
        raise ValueError("DiffusionGemma training takes one conversation per microbatch")
    device = input_ids.device

    # The whole conversation: the inputs, plus the last label (the closing turn token).
    last = labels[n - 1 : n]
    length = n + int(last.item() != IGNORE_INDEX)
    tokens = F.pad(input_ids, (0, 1))
    if length > n:
        tokens[n] = last[0]

    supervised = torch.zeros(length, dtype=torch.bool, device=device)
    supervised[1:] = labels[: length - 1] != IGNORE_INDEX
    if not supervised.any():
        raise ValueError("the conversation has no supervised token")
    idx = torch.arange(length, device=device)
    span_starts = supervised & ~F.pad(supervised, (1, 0))[:-1]
    span_end = int(idx[supervised].max())
    prefix_len = int(idx[span_starts].max())
    response_len = span_end - prefix_len + 1

    num_blocks = (response_len - 1) // canvas_length + 1
    block = int((torch.rand(1, device=device, generator=generator) * num_blocks).long())
    cutoff = prefix_len + block * canvas_length
    offsets = torch.arange(canvas_length, device=device)
    in_response = offsets < response_len - block * canvas_length
    target = torch.where(
        in_response,
        tokens[:length][(cutoff + offsets).clamp(max=length - 1)],
        eos_token_id,
    )

    t = _EPS + (1 - 2 * _EPS) * torch.rand(1, 1, device=device, generator=generator)
    corrupt = torch.rand(1, canvas_length, device=device, generator=generator) < t
    noise = torch.randint(
        vocab_size, (1, canvas_length), device=device, generator=generator
    )
    canvas_ids = torch.where(corrupt, noise, target)[0]
    # TRL draws this after the first (gradient-free) pass, which draws nothing.
    self_conditioning = (
        torch.rand(1, device=device, generator=generator) < _SELF_CONDITIONING_P
    )[0]

    encoder_labels = torch.full_like(tokens, IGNORE_INDEX)
    encoder_labels[: length - 1] = tokens[1:length]
    return DiffusionBatch(
        tokens=tokens,
        labels=torch.cat([encoder_labels, target]),
        canvas_ids=canvas_ids,
        cutoff=cutoff,
        length=length,
        self_conditioning=self_conditioning,
    )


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


__all__ = [
    "DiffusionBatch",
    "DiffusionCollator",
    "DiffusionGemmaLoss",
    "diffusion_batch",
    "rank_generator",
]
