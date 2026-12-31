# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""V-JEPA 2 recipes.

Attention: ``torch.nn.functional.scaled_dot_product_attention``. It is
bidirectional over all tokens with no mask, so FlexAttention has nothing to add.

Precision (the reference's ``dtype: bfloat16``): float32 parameters, gradients
and optimizer states, bfloat16 ``torch.autocast`` in the forward pass. The
reference also uses a ``GradScaler``; bfloat16 does not need one.

Paths come from the environment::

    VJEPA_DATA_DIR      decoded videos (scripts/vjepa/decode_videos.py)
    VJEPA_INIT_CKPT     converted released weights (scripts/vjepa/convert.py)
"""

import os

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.optim.optim import Optim
from torchtitan.components.optim.optimizer import AdamW, OptimizersContainer
from torchtitan.config import DebugConfig, PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.vjepa import vit_large_config
from torchtitan.models.vjepa.data import VJepaDataLoader
from torchtitan.models.vjepa.loss import VJepaLoss
from torchtitan.models.vjepa.trainer import VJepaTrainer, WarmupCosineLR
from torchtitan.observability.metrics import MetricsProcessor, TensorBoardLogger

_BATCH_SIZE = 24
_PATCHES_PER_CLIP = 2048
# Biases and LayerNorm weights, the reference's 1-D parameters, get no decay.
_NO_DECAY = r"(\.bias|norm\.weight)$"


def _adamw(pattern: str, weight_decay: float) -> AdamW.Config:
    return AdamW.Config(
        pattern=pattern,
        lr=5.25e-4,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=weight_decay,
    )


def vjepa2_vitl_continued() -> VJepaTrainer.Config:
    """Continued pretraining of ViT-L/16 256px from the released weights.

    Hyperparameters are ``configs/train/vitl16/pretrain-256px-16f.yaml``. The
    optimizer state is fresh: the released one is not loaded.
    """
    data_dir = os.environ.get("VJEPA_DATA_DIR", "vjepa_data")
    return VJepaTrainer.Config(
        model=vit_large_config(),
        # Required by the trainer; V-JEPA has no tokenizer or HF adapter.
        hf_assets_path=".",
        dataloader=VJepaDataLoader.Config(data_dir=data_dir),
        loss=VJepaLoss.Config(),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=_BATCH_SIZE * _PATCHES_PER_CLIP,
            steps=3000,  # 10 "epochs" of ipe=300
            # Masks change the context length every step.
            disable_accelerator_graphs=True,
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[_adamw(_NO_DECAY, 0.0), _adamw(r".*", 0.04)]
            ),
            # warmup=40 epochs * ipe 300; a shorter run stays inside warmup.
            lr_scheduler=WarmupCosineLR.Config(warmup_steps=12_000, total_steps=15_000),
            max_norm=float("inf"),  # The reference does not clip.
        ),
        ema_momentum=(0.99925, 0.99925),
        parallelism=ParallelismConfig(data_parallel_shard_degree=-1),
        precision=PrecisionConfig(
            dtype="float32", param_dtype="float32", reduce_dtype="float32"
        ),
        debug=DebugConfig(seed=239),
        metrics=MetricsProcessor.Config(
            log_freq=10, loggers=[TensorBoardLogger.Config()]
        ),
        checkpointer=CheckpointManager.Config(
            interval=300,
            initial_load_path=os.environ.get("VJEPA_INIT_CKPT") or None,
            last_save_model_only=False,  # Keep the last step resumable.
        ),
    )


def vjepa2_vitl_short() -> VJepaTrainer.Config:
    """200 steps of :func:`vjepa2_vitl_continued`, to check a setup and a resume."""
    config = vjepa2_vitl_continued()
    config.training.steps = 200
    # pyrefly: ignore [missing-attribute]
    config.checkpointer.interval = 100
    config.metrics.log_freq = 5
    return config
