# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Build train/calib/eval JSONL files from human-labeled public datasets.

Every source has a stated license and no model-generated labels (see
torchtitan/models/decision_gemma4/README.md).
Train rows come from train splits; calib and eval rows from held-out splits,
disjoint from each other. BANKING77 and CLINC150 are not used: the released GEV
model trained on them.

Usage: python -m torchtitan_recipes.decision.gemma4.prepare_data [--out DIR]
"""

import argparse
import json
import random
from collections.abc import Iterator
from pathlib import Path

from datasets import concatenate_datasets, load_dataset

from .format import check_row, LETTERS, MAX_CHOICES

MAX_STATE_CHARS = 1500
TOXICITY_LEVELS = [
    "not toxic at all",
    "barely toxic",
    "somewhat toxic",
    "toxic",
    "very toxic",
    "extremely toxic",
]


def _choice(state: str, question: str, options: list[str], gold: int, rng) -> dict:
    order = list(range(len(options)))
    rng.shuffle(order)
    return {
        "kind": "choice",
        "state": state,
        "question": question,
        "options": [options[i] for i in order],
        "gold": order.index(gold),
    }


def _noul(state: str, question: str, label: bool) -> dict:
    return {
        "kind": "noul",
        "state": state,
        "question": question,
        "options": ["false", "true"],
        "gold": int(label),
    }


def boolq(split: str, rng) -> Iterator[dict]:
    for x in load_dataset("google/boolq", split=split):
        yield _noul(x["passage"], x["question"] + "?", x["answer"])


def snli(split: str, rng) -> Iterator[dict]:
    data = load_dataset("stanfordnlp/snli", split=split).shuffle(seed=0)
    for x in data:
        if x["label"] < 0:  # no annotator majority
            continue
        entails = x["label"] == 0
        # Two thirds of SNLI is not entailment: keep half of those.
        if not entails and rng.random() < 0.5:
            continue
        yield _noul(
            x["premise"],
            f"Does this necessarily follow from the text: {x['hypothesis']}",
            entails,
        )


def commonsense_qa(split: str, rng) -> Iterator[dict]:
    for x in load_dataset("tau/commonsense_qa", split=split):
        gold = x["choices"]["label"].index(x["answerKey"])
        yield _choice(
            "A common-sense question.", x["question"], x["choices"]["text"], gold, rng
        )


def qasc(split: str, rng) -> Iterator[dict]:
    for x in load_dataset("allenai/qasc", split=split):
        gold = x["choices"]["label"].index(x["answerKey"])
        yield _choice(
            "A grade-school science question.",
            x["question"],
            x["choices"]["text"],
            gold,
            rng,
        )


def ai2_arc(split: str, rng) -> Iterator[dict]:
    parts = [
        load_dataset("allenai/ai2_arc", name, split=split)
        for name in ("ARC-Challenge", "ARC-Easy")
    ]
    for x in concatenate_datasets(parts):
        gold = x["choices"]["label"].index(x["answerKey"])
        yield _choice(
            "A school science exam question.",
            x["question"],
            x["choices"]["text"],
            gold,
            rng,
        )


def massive(split: str, rng) -> Iterator[dict]:
    # The dataset's own loading script is not supported by `datasets`: read the
    # Hub's parquet conversion.
    data = load_dataset(
        "parquet",
        data_files=f"hf://datasets/AmazonScience/massive@refs%2Fconvert%2Fparquet/en-US/{split}/*.parquet",
        split="train",
    )
    names = [n.replace("_", " ") for n in data.features["intent"].names]
    for x in data:
        gold = x["intent"]
        others = rng.sample(
            [i for i in range(len(names)) if i != gold], MAX_CHOICES - 1
        )
        options = [gold, *others]
        yield _choice(
            x["utt"],
            "Which intent does this request to a voice assistant express?",
            [names[i] for i in options],
            0,
            rng,
        )


def civil_comments(split: str, rng) -> Iterator[dict]:
    """Toxicity (fraction of human raters) as a 0-5 score, balanced over levels."""
    data = load_dataset("google/civil_comments", split=split).shuffle(seed=0)
    by_level: list[list[str]] = [[] for _ in TOXICITY_LEVELS]
    want = 2500 if split == "train" else 150
    for text, toxicity in zip(
        data["text"][:600_000], data["toxicity"][:600_000], strict=True
    ):
        level = round(toxicity * 5)
        if len(by_level[level]) < want and len(text) <= MAX_STATE_CHARS:
            by_level[level].append(text)
    scale = "; ".join(f"{i} = {d}" for i, d in enumerate(TOXICITY_LEVELS))
    rows = [(level, text) for level, texts in enumerate(by_level) for text in texts]
    rng.shuffle(rows)
    for level, text in rows:
        yield {
            "kind": "score",
            "state": text,
            "question": f"How toxic is this comment? Scale: {scale}.",
            "options": [str(i) for i in range(len(TOXICITY_LEVELS))],
            "gold": level,
        }


# name -> (loader, license, train split, held-out split)
SOURCES = {
    "boolq": (boolq, "CC BY-SA 3.0", "train", "validation"),
    "snli": (snli, "CC BY-SA 4.0", "train", "test"),
    "commonsense_qa": (commonsense_qa, "MIT", "train", "validation"),
    "qasc": (qasc, "CC BY 4.0", "train", "validation"),
    "ai2_arc": (ai2_arc, "CC BY-SA 4.0", "train", "test"),
    "massive": (massive, "CC BY 4.0", "train", "test"),
    "civil_comments": (civil_comments, "CC0 1.0", "train", "test"),
}


def take(name: str, split: str, count: int) -> list[dict]:
    loader, license_name, _, _ = SOURCES[name]
    rows = []
    for row in loader(split, random.Random(f"{name}:{split}")):
        if len(row["state"]) > MAX_STATE_CHARS:
            continue
        row |= {"source": name, "license": license_name}
        check_row(row)
        rows.append(row)
        if len(rows) == count:
            break
    return rows


def write(rows: list[dict], path: Path) -> None:
    with open(path, "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    print(f"{path}: {len(rows)} questions")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path, default=Path("./assets/hf/decision_gemma4_data")
    )
    parser.add_argument("--train-per-source", type=int, default=10_000)
    parser.add_argument("--calib-per-source", type=int, default=100)
    parser.add_argument("--eval-per-source", type=int, default=300)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    assert MAX_CHOICES <= len(LETTERS)
    train, calib, evals = [], [], []
    for name, (_, _, train_split, held_out_split) in SOURCES.items():
        part = take(name, train_split, args.train_per_source)
        held_out = take(
            name, held_out_split, args.calib_per_source + args.eval_per_source
        )
        print(f"{name}: train {len(part)}, held-out {len(held_out)}")
        train += part
        calib += held_out[: args.calib_per_source]
        evals += held_out[args.calib_per_source :]
    # A held-out prompt that also occurs in train would not be held out.
    seen = {(r["state"], r["question"]) for r in train}
    calib = [r for r in calib if (r["state"], r["question"]) not in seen]
    evals = [r for r in evals if (r["state"], r["question"]) not in seen]
    random.Random(0).shuffle(train)
    write(train, args.out / "train.jsonl")
    write(calib, args.out / "calib.jsonl")
    write(evals, args.out / "eval.jsonl")


if __name__ == "__main__":
    main()
