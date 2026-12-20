# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma 4 model recipes."""

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.experiments.gemma4 import build_model_config
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.trainer import Trainer

from torchtitan_recipes.data import c4_document_capacity


def _gemma4(
    flavor: str, hf_dir: str, lr: float, seq_len: int | None = None
) -> Trainer.Config:
    parallelism = ParallelismConfig()
    model_config = build_model_config(flavor, seq_len=seq_len, parallelism=parallelism)
    num_tokens_per_microbatch_per_dp_rank = model_config.max_context_length
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_config),
            ),
        ),
        hf_assets_path=f"./assets/hf/{hf_dir}",
        model=model_config,
        dataloader=GrainDataLoader.Config(
            max_num_documents=c4_document_capacity(
                num_tokens_per_microbatch_per_dp_rank
            ),
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4"]),
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=lr)]
            ),
            lr_scheduler=LRSchedulersContainer.Config(warmup_steps=200),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=num_tokens_per_microbatch_per_dp_rank,
            steps=1000,
        ),
        parallelism=parallelism,
        checkpointer=None,
        activation_remat=FullActivationRematConfig(),
    )


def gemma4_e2b(seq_len: int | None = None) -> Trainer.Config:
    return _gemma4("e2b", "gemma-4-E2B", 5e-05, seq_len)


def gemma4_e2b_it(seq_len: int | None = None) -> Trainer.Config:
    return _gemma4("e2b", "gemma-4-E2B-it", 5e-05, seq_len)


def gemma4_e4b(seq_len: int | None = None) -> Trainer.Config:
    return _gemma4("e4b", "gemma-4-E4B", 5e-05, seq_len)


def gemma4_e4b_it(seq_len: int | None = None) -> Trainer.Config:
    return _gemma4("e4b", "gemma-4-E4B-it", 5e-05, seq_len)


def gemma4_12b(seq_len: int | None = None) -> Trainer.Config:
    return _gemma4("12b", "gemma-4-12B", 2e-05, seq_len)


def gemma4_12b_it(seq_len: int | None = None) -> Trainer.Config:
    return _gemma4("12b", "gemma-4-12B-it", 2e-05, seq_len)


def gemma4_26b_a4b(seq_len: int | None = None) -> Trainer.Config:
    return _gemma4("26b_a4b", "gemma-4-26B-A4B", 2e-05, seq_len)


def gemma4_26b_a4b_it(seq_len: int | None = None) -> Trainer.Config:
    return _gemma4("26b_a4b", "gemma-4-26B-A4B-it", 2e-05, seq_len)


def gemma4_31b(seq_len: int | None = None) -> Trainer.Config:
    return _gemma4("31b", "gemma-4-31B", 2e-05, seq_len)


def gemma4_31b_it(seq_len: int | None = None) -> Trainer.Config:
    return _gemma4("31b", "gemma-4-31B-it", 2e-05, seq_len)
