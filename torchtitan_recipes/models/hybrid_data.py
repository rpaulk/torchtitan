# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Environment overrides for the recipes of the hybrid models.

Unset, the recipes read C4 and Dolly and run their full step count.
``examples_hybrid/`` shows both data formats.

- ``HYBRID_TEXT_DATA``: ``{"text"}`` rows, for pretraining and CPT.
- ``HYBRID_CHAT_DATA``: ``{"instruction", "context", "response"}`` rows, for SFT
  and LoRA.
- ``HYBRID_CHAT_HELDOUT_DATA``: validation rows in the same format.

- ``HYBRID_STEPS``: number of training steps, for a short trial run.

A file needs at least one row per data-parallel rank.
"""

import os
from dataclasses import replace

from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.dataset import SingleDatasetConfig
from torchtitan.components.data.sources import HuggingFaceRandomAccessSource
from torchtitan.components.data.text_datasets import TextProcessor
from torchtitan.trainer import Trainer


def _jsonl(path: str) -> HuggingFaceRandomAccessSource.Config:
    return HuggingFaceRandomAccessSource.Config(
        path="json", split="train", load_dataset_kwargs={"data_files": path}
    )


def _with_source(dataloader, path: str) -> None:
    packing = dataloader.dataset
    dataset = replace(packing.dataset, source=_jsonl(path))
    dataloader.dataset = replace(packing, dataset=dataset)


def apply_environment(config: Trainer.Config) -> Trainer.Config:
    """Apply the environment variables above to a recipe config."""
    if steps := os.environ.get("HYBRID_STEPS"):
        config.training.steps = int(steps)
    if isinstance(config.dataloader.dataset, ConcatThenSplitPackingConfig):
        if path := os.environ.get("HYBRID_TEXT_DATA"):
            config.dataloader.dataset = ConcatThenSplitPackingConfig(
                dataset=SingleDatasetConfig(
                    source=_jsonl(path), processor=TextProcessor.Config()
                )
            )
        return config
    if path := os.environ.get("HYBRID_CHAT_DATA"):
        _with_source(config.dataloader, path)
    if path := os.environ.get("HYBRID_CHAT_HELDOUT_DATA"):
        assert config.validator is not None
        _with_source(config.validator.dataloader, path)
    return config
