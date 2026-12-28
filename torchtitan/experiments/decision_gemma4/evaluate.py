# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Accuracy and calibration of a decision model, run with transformers on one GPU.

Loads HF weights (the base model or a full fine-tune's HF export), merges a PEFT
adapter if given, and reads either the option letters from ``lm_head`` or the 24
slots of the decision head. A temperature per question kind is fitted on
``calib.jsonl``; ``eval.jsonl`` is reported with and without it.

Usage:
  python -m torchtitan.experiments.decision_gemma4.evaluate --readout slots \
    --weights ./assets/hf/gemma-4-26B-A4B-it \
    --adapter outputs/lora_slots/peft/adapter \
    --head-file outputs/lora_slots/peft/head.safetensors --out result.json
"""

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

from torchtitan_recipes.decision.evaluate import metrics, nll

from .format import (
    KINDS,
    letter_order,
    letter_prompt,
    LETTERS,
    SLOT_RANGES,
    slots_prompt,
)
from .model import HEAD_PREFIX


def merge_adapter(model: torch.nn.Module, adapter_dir: str) -> None:
    """``W += alpha / r * B @ A`` for every PEFT LoRA pair (no peft needed)."""
    config = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    scale = config["lora_alpha"] / config["r"]
    state = load_file(Path(adapter_dir) / "adapter_model.safetensors")
    merged = 0
    for key, a in state.items():
        if not key.endswith(".lora_A.weight"):
            continue
        name = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
        weight = model.get_submodule(name).weight
        b = state[key.replace(".lora_A.", ".lora_B.")]
        delta = b.to(weight.device).float() @ a.to(weight.device).float()
        weight.data = (weight.data.float() + scale * delta).to(weight.dtype)
        merged += 1
    if 2 * merged != len(state):
        raise ValueError(f"merged {merged} modules from {len(state)} adapter tensors")


def load_head(weights: str, head_file: str | None) -> tuple[torch.Tensor, torch.Tensor]:
    if head_file:
        head = load_file(head_file)
        return head["proj.weight"], head["proj.bias"]
    # A full fine-tune's export keeps the head next to the HF weights.
    head = {}
    for path in Path(weights).glob("*.safetensors"):
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                if key.startswith(HEAD_PREFIX):
                    head[key.removeprefix(HEAD_PREFIX)] = f.get_tensor(key)
    return head["proj.weight"], head["proj.bias"]


class Scorer:
    """Logits over each row's options, in ``row["options"]`` order."""

    def __init__(
        self,
        weights: str,
        *,
        readout: str,
        tokenizer: str,
        adapter: str | None = None,
        head_file: str | None = None,
    ):
        self.readout = readout
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer, padding_side="left")
        self.model = Gemma4ForConditionalGeneration.from_pretrained(
            weights, dtype=torch.bfloat16, device_map="cuda"
        ).eval()
        if adapter:
            merge_adapter(self.model, adapter)
        if readout == "slots":
            self.head = [t.float().cuda() for t in load_head(weights, head_file)]

    @torch.no_grad()
    def __call__(self, rows: list[dict], batch_size: int = 8) -> list[torch.Tensor]:
        render = (
            slots_prompt if self.readout == "slots" else lambda r: letter_prompt(r)[0]
        )
        out = []
        for i in range(0, len(rows), batch_size):
            batch = rows[i : i + batch_size]
            texts = [self.tokenizer.bos_token + render(r) for r in batch]
            enc = self.tokenizer(
                texts, return_tensors="pt", padding=True, add_special_tokens=False
            ).to("cuda")
            position_ids = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
            if self.readout == "slots":
                hidden = self.model.model(
                    **enc, position_ids=position_ids, use_cache=False
                ).last_hidden_state[:, -1]
                z = hidden.float() @ self.head[0].T + self.head[1]
                logits = 30.0 * torch.tanh(z / 30.0)
                for row, lg in zip(batch, logits.cpu()):
                    start = SLOT_RANGES[row["kind"]][0]
                    out.append(lg[start : start + len(row["options"])])
            else:
                logits = self.model(
                    **enc, position_ids=position_ids, logits_to_keep=1, use_cache=False
                ).logits[:, -1]
                for row, lg in zip(batch, logits.float().cpu()):
                    ids = [
                        self.tokenizer.encode(" " + c, add_special_tokens=False)
                        for c in LETTERS[: len(row["options"])]
                    ]
                    assert all(len(x) == 1 for x in ids)
                    letters = lg[[x[0] for x in ids]]
                    scores = torch.empty_like(letters)
                    scores[torch.tensor(letter_order(row))] = letters
                    out.append(scores)
        return out


def evaluate(calib_logits, calib, logits, rows) -> dict:
    grid = [math.exp(x / 20) for x in range(-40, 61)]
    temperature = {}
    for kind in KINDS:
        idx = [i for i, r in enumerate(calib) if r["kind"] == kind]
        if idx:
            part = [calib_logits[i] for i in idx], [calib[i] for i in idx]
            temperature[kind] = min(grid, key=lambda t: nll(*part, t))
    probs = [torch.softmax(lg / temperature[r["kind"]], -1) for lg, r in zip(logits, rows)]
    raw = [torch.softmax(lg, -1) for lg in logits]

    def summarize(idx: list[int]) -> dict:
        part = [rows[i] for i in idx]
        result = metrics([probs[i] for i in idx], part)
        result["ece_at_t1"] = metrics([raw[i] for i in idx], part)["ece"]
        result["nll"] = -sum(
            math.log(max(probs[i][rows[i]["gold"]].item(), 1e-12)) for i in idx
        ) / len(idx)
        score = [i for i in idx if rows[i]["kind"] == "score"]
        if score:
            result["score_mae"] = sum(
                abs(
                    (probs[i] * torch.arange(len(probs[i]))).sum().item()
                    - rows[i]["gold"]
                )
                for i in score
            ) / len(score)
        return {k: round(v, 4) for k, v in result.items()}

    report = {
        "temperature": {k: round(v, 3) for k, v in temperature.items()},
        "all": summarize(list(range(len(rows)))),
    }
    for field, values in (
        ("kind", KINDS),
        ("source", sorted({r["source"] for r in rows})),
    ):
        for value in values:
            idx = [i for i, r in enumerate(rows) if r[field] == value]
            if idx:
                report[value] = summarize(idx)
    return report


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--readout", required=True, choices=("letter", "slots"))
    parser.add_argument("--adapter")
    parser.add_argument("--head-file")
    parser.add_argument("--tokenizer", default="./assets/hf/gemma-4-26B-A4B-it")
    parser.add_argument(
        "--data", type=Path, default=Path("./assets/hf/decision_gemma4_data")
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    scorer = Scorer(
        args.weights,
        readout=args.readout,
        tokenizer=args.tokenizer,
        adapter=args.adapter,
        head_file=args.head_file,
    )
    calib, rows = load_rows(args.data / "calib.jsonl"), load_rows(
        args.data / "eval.jsonl"
    )
    # Padding must not change a row's scores: compare a batch with single rows.
    probe = rows[: args.batch_size]
    batched = scorer(probe, args.batch_size)
    single = scorer(probe, 1)
    drift = max((a - b).abs().max().item() for a, b in zip(batched, single))
    report = evaluate(
        scorer(calib, args.batch_size), calib, scorer(rows, args.batch_size), rows
    )
    report["batched_vs_single_max_logit_diff"] = drift
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)


if __name__ == "__main__":
    main()
