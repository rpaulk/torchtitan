# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Local data for the recipes.

The recipes train on public datasets by default. Set ``RECIPE_TRAIN_FILE``
(and, for SFT and LoRA, ``RECIPE_HELDOUT_FILE``) to train on local JSON
lines files in the formats of ``examples/``. A file needs at least one row per
data-parallel rank.
"""

import os
from dataclasses import replace

from torchtitan.components.data.sources import HuggingFaceRandomAccessSource
from torchtitan.trainer import Trainer

from . import common

TRAIN_FILE_ENV = "RECIPE_TRAIN_FILE"
HELDOUT_FILE_ENV = "RECIPE_HELDOUT_FILE"


def with_local_data(config: Trainer.Config) -> Trainer.Config:
    """Read the files named by the variables above instead of C4 or Dolly."""
    loaders = [(config.dataloader, TRAIN_FILE_ENV)]
    if config.validator is not None:
        loaders.append((config.validator.dataloader, HELDOUT_FILE_ENV))
    for loader, env in loaders:
        if path := os.environ.get(env):
            source = HuggingFaceRandomAccessSource.Config(
                path="json", split="train", load_dataset_kwargs={"data_files": path}
            )
            # pyrefly: ignore [missing-attribute]
            packing = loader.dataset
            # pyrefly: ignore [missing-attribute]
            loader.dataset = replace(
                packing, dataset=replace(packing.dataset, source=source)
            )
    return config


def with_chat_data(
    config: Trainer.Config, processor: common.TemplateChatProcessor.Config
) -> Trainer.Config:
    """Use ``processor`` in a ``common`` SFT or LoRA recipe, and apply local data."""
    assert config.validator is not None
    for loader in (config.dataloader, config.validator.dataloader):
        # pyrefly: ignore [missing-attribute]
        packing = loader.dataset
        # pyrefly: ignore [missing-attribute]
        loader.dataset = replace(
            packing, dataset=replace(packing.dataset, processor=processor)
        )
    return with_local_data(config)
