# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Data for the recipes in ``DENSE_RECIPES.md``.

The recipes train on public datasets by default. Set ``RECIPE_TRAIN_FILE``
(and, for SFT and LoRA, ``RECIPE_HELDOUT_FILE``) to train on local JSON
lines files in the formats of ``examples/``.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.dataset import SingleDatasetConfig
from torchtitan.components.data.packing import FirstFitPackingConfig
from torchtitan.components.data.sources import HuggingFaceRandomAccessSource
from torchtitan.components.data.text_datasets import ChatProcessor, TextProcessor
from torchtitan.components.data.types import DatasetBuildContext
from torchtitan.trainer import Trainer

from . import common

TRAIN_FILE_ENV = "RECIPE_TRAIN_FILE"
HELDOUT_FILE_ENV = "RECIPE_HELDOUT_FILE"


class _WithoutBos:
    """The tokenizer, adding no BOS beyond what the chat template renders."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    def encode(self, text: str, **kwargs: Any) -> list[int]:
        return self._tokenizer.encode(text, **{**kwargs, "add_bos": False})

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tokenizer, name)


class ReleasedChatProcessor(ChatProcessor):
    """``ChatProcessor`` producing the token ids of ``transformers``.

    ``ChatProcessor`` prepends the tokenizer's BOS to the rendered text; the
    Phi-4 and Granite chat formats do not start with one.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(ChatProcessor.Config):
        end_of_turn_token: str
        """Token the chat template ends an assistant turn with."""
        chat_template_path: str | None = None
        """Template file replacing the tokenizer's own."""
        chat_template_prefix: str = ""
        """Jinja put before the template file, to set its variables."""

    def __init__(self, config: Config, *, context: DatasetBuildContext) -> None:
        super().__init__(config, context=context)
        if config.chat_template_path is not None:
            context.tokenizer.set_chat_template(
                config.chat_template_prefix
                + Path(config.chat_template_path).read_text()
            )
        eos_id = context.tokenizer.token_to_id(config.end_of_turn_token)
        if eos_id is None:
            raise ValueError(f"Tokenizer has no {config.end_of_turn_token!r} token")
        self._eos_id = eos_id
        self._tokenizer = _WithoutBos(context.tokenizer)


def _json_lines(path: str) -> HuggingFaceRandomAccessSource.Config:
    return HuggingFaceRandomAccessSource.Config(
        path="json", split="train", load_dataset_kwargs={"data_files": path}
    )


def _is_kept(sample: Any) -> bool:
    """The processors return None for samples they cannot use."""
    return sample is not None


def with_text_data(config: Trainer.Config) -> Trainer.Config:
    """Train on ``RECIPE_TRAIN_FILE`` instead of C4, if it is set."""
    if path := os.environ.get(TRAIN_FILE_ENV):
        config.dataloader = GrainDataLoader.Config(
            max_num_documents=config.dataloader.max_num_documents,
            dataset=ConcatThenSplitPackingConfig(
                dataset=SingleDatasetConfig(
                    source=_json_lines(path),
                    processor=TextProcessor.Config(),
                    post_filters=(_is_kept,),
                )
            ),
        )
    return config


def with_chat_data(
    config: Trainer.Config, processor: ReleasedChatProcessor.Config
) -> Trainer.Config:
    """Replace the chat data of a ``common`` SFT or LoRA recipe.

    Dolly rows are the default; a local file uses the same three fields.
    """

    def dataloader(env: str, split: str) -> GrainDataLoader.Config:
        if path := os.environ.get(env):
            source = _json_lines(path)
        else:
            source = HuggingFaceRandomAccessSource.Config(
                path=common._SFT_DATASET, split=split
            )
        return GrainDataLoader.Config(
            max_num_documents=config.dataloader.max_num_documents,
            dataset=FirstFitPackingConfig(
                dataset=SingleDatasetConfig(
                    source=source, processor=processor, post_filters=(_is_kept,)
                )
            ),
        )

    assert config.validator is not None
    config.validator.dataloader = dataloader(HELDOUT_FILE_ENV, common._SFT_HELDOUT_SPLIT)
    config.dataloader = dataloader(TRAIN_FILE_ENV, common._SFT_TRAIN_SPLIT)
    return config
