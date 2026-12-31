# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Typed-decision formats: the question kinds, the slot layout and the two prompts.

A row is ``{"kind", "state", "question", "options", "gold"}``:
``noul`` has options ``["false", "true"]``, ``score`` has levels ``"0"``..``"5"``
and ``choice`` has 2-16 option strings. ``gold`` indexes ``options``.

- ``letter`` readout: the answer is one token that ``lm_head`` predicts, in the
  prompt format of ``torchtitan_recipes.decision.qwen3``.
- ``slots`` readout (GEV-style, template ``bare-v1``): a 24-output head is read at
  the last prompt token.

Both prompts are encoded with a leading BOS token.
"""

import random
import string
import zlib

from torchtitan.models.decision_gemma4.model import NUM_SLOTS

LETTERS = string.ascii_uppercase
KINDS = ("noul", "score", "choice")
# Released judge_config.json of autotrust/GEV-26B-Decide.
SLOT_RANGES = {"noul": (0, 2), "score": (2, 8), "choice": (8, 24)}
MAX_CHOICES = SLOT_RANGES["choice"][1] - SLOT_RANGES["choice"][0]
# A slots label is num_options * _LABEL_BASE + gold_slot, so the loss can mask the
# inactive slots of the row without a second tensor in the batch.
_LABEL_BASE = 32


def check_row(row: dict) -> None:
    start, end = SLOT_RANGES[row["kind"]]
    n = len(row["options"])
    if not (2 <= n <= end - start and 0 <= row["gold"] < n):
        raise ValueError(f"Bad {row['kind']} row: {n} options, gold {row['gold']}")


def slots_prompt(row: dict) -> str:
    options = row["options"]
    if row["kind"] == "choice":
        options = [f"{LETTERS[i]}) {o}" for i, o in enumerate(options)]
    return (
        f"[kind] {row['kind']}\n[state] {row['state']}\n"
        f"[question] {row['question']}\n[options]\n" + "\n".join(options) + "\n[decision]:"
    )


def encode_slot_label(row: dict) -> int:
    check_row(row)
    start, _ = SLOT_RANGES[row["kind"]]
    return len(row["options"]) * _LABEL_BASE + start + row["gold"]


def decode_slot_label(label):
    """(num_options, gold_slot); works on ints and integer tensors."""
    return label // _LABEL_BASE, label % _LABEL_BASE


def letter_order(row: dict) -> list[int]:
    """Option indices in the order the letter prompt lists them.

    ``noul``'s Yes/No order is shuffled, seeded by the row, so the letter does not
    give away the answer; ``choice`` options are already shuffled in the data.
    """
    order = list(range(len(row["options"])))
    if row["kind"] == "noul":
        random.Random(zlib.crc32((row["state"] + row["question"]).encode())).shuffle(
            order
        )
    return order


def letter_prompt(row: dict) -> tuple[str, str]:
    """``(prompt, answer)``; ``answer`` is the gold letter with a leading space."""
    check_row(row)
    order = letter_order(row)
    names = {"false": "No", "true": "Yes"} if row["kind"] == "noul" else {}
    options = "\n".join(
        f"{LETTERS[i]}) {names.get(row['options'][j], row['options'][j])}"
        for i, j in enumerate(order)
    )
    title = {"noul": "yes/no", "choice": "choice", "score": "ordered scale"}[row["kind"]]
    prompt = (
        f"Context:\n{row['state']}\n\nQuestion ({title}): "
        f"{row['question']}\nOptions:\n{options}\nAnswer:"
    )
    return prompt, " " + LETTERS[order.index(row["gold"])]
