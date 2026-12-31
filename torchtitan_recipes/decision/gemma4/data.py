# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Training samples and loss for both readouts."""

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F

from torchtitan.components.data.dataset import SampleProcessor, TextSequence
from torchtitan.components.data.types import DatasetBuildContext
from torchtitan.components.loss import IGNORE_INDEX, Loss
from .format import (
    decode_slot_label,
    encode_slot_label,
    letter_prompt,
    NUM_SLOTS,
    SLOT_RANGES,
    slots_prompt,
)


class DecisionProcessor(SampleProcessor):
    """``[BOS] prompt``, supervising only the last position (the answer)."""

    @dataclass(kw_only=True, slots=True)
    class Config(SampleProcessor.Config):
        readout: Literal["letter", "slots"]
        """"letter" or "slots"."""

    def __init__(self, config: Config, *, context: DatasetBuildContext) -> None:
        if config.readout not in ("letter", "slots"):
            raise ValueError(f"Unknown readout {config.readout!r}")
        self._readout = config.readout
        self._tokenizer = context.tokenizer
        self._max_context_length = context.max_context_length

    def __call__(self, sample: dict, rng: np.random.Generator) -> TextSequence:
        del rng
        if self._readout == "letter":
            text, answer = letter_prompt(sample)
            answer_ids = self._tokenizer.encode(answer, add_bos=False, add_eos=False)
            if len(answer_ids) != 1:
                raise ValueError(f"Answer must be one token, got {answer!r}")
            label = answer_ids[0]
        else:
            text, label = slots_prompt(sample), encode_slot_label(sample)
        prompt = self._tokenizer.encode(text, add_bos=True, add_eos=False)
        # Packing would split an over-length row into separate documents.
        if len(prompt) > self._max_context_length:
            raise ValueError(
                f"Decision row has {len(prompt)} tokens, more than "
                f"max_context_length={self._max_context_length}"
            )
        labels = np.full(len(prompt), IGNORE_INDEX, dtype=np.int64)
        labels[-1] = label
        return TextSequence(input_ids=np.asarray(prompt, dtype=np.int64), labels=labels)


def active_slot_mask(labels: torch.Tensor) -> torch.Tensor:
    """``[S, 24]`` mask of each row's active slots; all true for ignored rows."""
    num_options, slot = decode_slot_label(labels.clamp(min=0))
    start = torch.full_like(slot, SLOT_RANGES["noul"][0])
    for kind in ("score", "choice"):
        first = SLOT_RANGES[kind][0]
        start = torch.where(slot >= first, torch.full_like(start, first), start)
    index = torch.arange(NUM_SLOTS, device=labels.device)
    mask = (index >= start[:, None]) & (index < (start + num_options)[:, None])
    return mask | (labels == IGNORE_INDEX)[:, None]


class SlotCrossEntropyLoss(Loss[torch.Tensor]):
    """Cross-entropy over the active slots of the 24-output head.

    ``labels`` are ``format.encode_slot_label`` values. Summed and divided by the
    global token count, like ``CrossEntropyLoss``.
    """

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
        **loss_inputs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del loss_inputs
        logits = pred.float().masked_fill(~active_slot_mask(labels), float("-inf"))
        target = torch.where(
            labels == IGNORE_INDEX, labels, decode_slot_label(labels)[1]
        )
        loss = F.cross_entropy(
            logits, target, ignore_index=IGNORE_INDEX, reduction="sum"
        )
        if global_loss_token_counts is not None:
            loss = loss / global_loss_token_counts
        return loss, {}
