# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DiffusionGemma recipes: supervised fine-tuning on GSM8K, FSDP over all GPUs.

Objective and hyperparameters are TRL's ``examples/sft_diffusion_gemma``, full fine-tuning
(its LoRA variant is not ported): AdamW 1.5e-4, betas (0.95, 0.99), weight decay 1e-4, 25 warmup
steps then cosine to 10%, 800 steps, 8 conversations of up to 1024 tokens per step, MoE router
frozen. The full fine-tune lowers the loss but damages generation (in transformers too): see
torchtitan/models/diffusion_gemma/README.md before using it.

  MODULE=torchtitan_recipes.models.diffusiongemma CONFIG=diffusiongemma_26b_a4b_it_sft \\
    ./run_train.sh
"""

from typing import Any

from renderers import Message

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import (
    GrainDataLoader,
    HuggingFaceRandomAccessSource,
    SingleDatasetConfig,
)
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.diffusion_gemma import build_model_config
from torchtitan.models.diffusion_gemma.objective import (
    DiffusionCollator,
    DiffusionGemmaLoss,
)
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer

from .local_data import _is_kept, ReleasedChatProcessor

HF_ASSETS = "./assets/hf/diffusiongemma-26B-A4B-it"
_SEQ_LEN = 1024
_GLOBAL_BATCH = 8
_ROUTER = r".*\.moe\.(gate\.weight|scale|per_expert_scale)$"


def gsm8k_messages(sample: dict[str, Any]) -> list[Message]:
    return [
        {"role": "user", "content": sample["question"]},
        {"role": "assistant", "content": sample["answer"]},
    ]


def _adamw(pattern: str, lr: float, weight_decay: float) -> AdamW.Config:
    return AdamW.Config(
        pattern=pattern, lr=lr, betas=(0.95, 0.99), weight_decay=weight_decay
    )


def diffusiongemma_26b_a4b_it_sft(attn_backend: str = "flex") -> Trainer.Config:
    parallelism = ParallelismConfig()  # FSDP over all GPUs
    model_config = build_model_config(
        "26b_a4b",
        parallelism=parallelism,
        seq_len=_SEQ_LEN,
        # FlexAttention on every layer, encoder and decoder.
        attn_backend=attn_backend,
        hf_assets_path=HF_ASSETS,
    )
    steps = 800
    return Trainer.Config(
        loss=DiffusionGemmaLoss.Config(canvas_length=model_config.canvas_length),
        hf_assets_path=HF_ASSETS,
        model=model_config,
        parallelism=parallelism,
        dataloader=GrainDataLoader.Config(
            dataset=SingleDatasetConfig(
                source=HuggingFaceRandomAccessSource.Config(
                    path="openai/gsm8k", name="main", split="train"
                ),
                processor=ReleasedChatProcessor.Config(
                    messages_fn=gsm8k_messages, end_of_turn_token="<turn|>"
                ),
                post_filters=(_is_kept,),
            ),
            collator=DiffusionCollator.Config(),
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[
                    _adamw(_ROUTER, 0.0, 0.0),  # first matching pattern wins
                    _adamw(r".*", 1.5e-4, 1e-4),
                ]
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=25, decay_type="cosine", min_lr_factor=0.1
            ),
            max_norm=1.0,
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=_SEQ_LEN,
            num_tokens_per_train_step=_GLOBAL_BATCH * _SEQ_LEN,
            steps=steps,
            # Not tested with accelerator graphs.
            disable_accelerator_graphs=True,
        ),
        metrics=MetricsProcessor.Config(log_freq=5),
        # Loads the HF safetensors from hf_assets_path.
        checkpointer=CheckpointManager.Config(
            initial_load_in_hf=True,
            last_save_in_hf=True,
            export_dtype="bfloat16",
        ),
        activation_remat=FullActivationRematConfig(),
    )
