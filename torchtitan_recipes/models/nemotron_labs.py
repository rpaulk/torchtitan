# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Nemotron-Labs-Diffusion 8B and Sigma 8B recipes: ``--module torchtitan_recipes.models.nemotron_labs``.

Continued pretraining on C4 and SFT on Dolly, both from the released weights,
with each model's own two-stream objective.
"""

import dataclasses

from torchtitan.components.data.text_datasets import ChatProcessor
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.components.optim import AdamW, OptimizersContainer
from torchtitan.models.nemotron_labs import build_model_config
from torchtitan.trainer import Trainer

from . import common
from .nemotron_labs_data import DiffusionCollator
from .nemotron_labs_loss import SummedTokenLoss, TwoStreamCrossEntropyLoss
from .nemotron_labs_sigma_data import SigmaCollator

# The report's diffusion loss weight (alpha), "across all training stages".
# The released config.json leaves dlm_loss_weight unset.
_DIFFUSION_WEIGHT = 0.3

DIFFUSION = common.ModelSpec(
    name="nemotron_labs_diffusion_8b",
    hf_name="Nemotron-Labs-Diffusion-8B",
    build_model_config=build_model_config,
    flavor="diffusion-8B",
    # The checkpoint tokenizer's own template is used instead.
    chat_template="",
    end_of_turn_token="",
    lora_targets=(),
)

SIGMA = common.ModelSpec(
    name="nemotron_labs_sigma_8b",
    hf_name="Nemotron-Labs-Sigma-8B",
    build_model_config=build_model_config,
    flavor="sigma-8B",
    chat_template="nemotron_labs_sigma.jinja",
    end_of_turn_token="<SPECIAL_11>",
    lora_targets=(),
)


def _set_optim(config: Trainer.Config, lr: float) -> None:
    """The report's AdamW: betas (0.9, 0.98), eps 1e-5, weight decay 0.1."""
    config.optim.optimizer = OptimizersContainer.Config(
        optimizers=[
            AdamW.Config(
                pattern=r".*", lr=lr, betas=(0.9, 0.98), eps=1e-5, weight_decay=0.1
            )
        ]
    )


def _use_checkpoint_template(config: Trainer.Config) -> None:
    """Replace the shared recipes' template processor with the tokenizer's own."""
    loaders = [config.dataloader]
    if config.validator is not None:
        loaders.append(config.validator.dataloader)
    for loader in loaders:
        # pyrefly: ignore [missing-attribute]
        packing = loader.dataset
        # pyrefly: ignore [missing-attribute]
        loader.dataset = dataclasses.replace(
            packing,
            dataset=dataclasses.replace(
                packing.dataset,
                processor=ChatProcessor.Config(messages_fn=common.dolly_messages),
            ),
        )


def _diffusion_objective(config: Trainer.Config, *, lr: float) -> Trainer.Config:
    model = config.model
    collator = DiffusionCollator.Config(
        # pyrefly: ignore [missing-attribute]
        mask_token_id=model.mask_token_id,
        diffusion_weight=_DIFFUSION_WEIGHT,
    )
    # pyrefly: ignore [missing-attribute]
    config.dataloader.collator = collator
    if config.validator is not None:
        # pyrefly: ignore [missing-attribute]
        config.validator.dataloader.collator = collator
    config.loss = ChunkedLossWrapper.Config(
        # pyrefly: ignore [missing-attribute]
        loss_fn=TwoStreamCrossEntropyLoss.Config(global_vocab_size=model.vocab_size)
    )
    _set_optim(config, lr)
    return config


def _sigma_objective(config: Trainer.Config, *, lr: float) -> Trainer.Config:
    model = config.model
    collator = SigmaCollator.Config(
        # pyrefly: ignore [missing-attribute]
        block_size=model.diffusion_block_size,
        # pyrefly: ignore [missing-attribute]
        embed_dim=model.diffusion.embed_dim,
        # pyrefly: ignore [missing-attribute]
        recon_probability=model.recon_probability,
    )
    # pyrefly: ignore [missing-attribute]
    config.dataloader.collator = collator
    if config.validator is not None:
        # pyrefly: ignore [missing-attribute]
        config.validator.dataloader.collator = collator
    config.loss = SummedTokenLoss.Config()
    # The final HF export refuses models with frozen parameters (it cannot write
    # LoRA adapters), and the embedding and schedule are frozen here.
    assert config.checkpointer is not None
    config.checkpointer = dataclasses.replace(
        config.checkpointer, last_save_in_hf=False
    )
    _set_optim(config, lr)
    return config


def nemotron_labs_diffusion_8b_cpt(
    hf_assets_path: str | None = None,
) -> Trainer.Config:
    return _diffusion_objective(
        common.continued_pretrain(
            DIFFUSION, seq_len=4096, hf_assets_path=hf_assets_path
        ),
        lr=1e-5,
    )


def nemotron_labs_diffusion_8b_sft(
    hf_assets_path: str | None = None,
) -> Trainer.Config:
    config = common.sft(DIFFUSION, hf_assets_path=hf_assets_path)
    _use_checkpoint_template(config)
    return _diffusion_objective(config, lr=2.5e-6)


def nemotron_labs_sigma_8b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return _sigma_objective(
        common.continued_pretrain(SIGMA, seq_len=4096, hf_assets_path=hf_assets_path),
        lr=1e-5,
    )


def nemotron_labs_sigma_8b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return _sigma_objective(common.sft(SIGMA, hf_assets_path=hf_assets_path), lr=2.5e-6)
