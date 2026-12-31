# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma 4 26B-A4B-it decision recipes: {full, LoRA} x {letter, slots} readout.

FlexAttention on every layer, FSDP over all visible GPUs (written for 8), full
activation rematerialization. See README.md.

  NGPU=8 MODULE=torchtitan.experiments.decision_gemma4.recipes \
    CONFIG=decision_gemma4_26b_lora_slots ./run_train.sh --output-dir outputs/lora_slots
"""

from torchtitan.components.checkpointer import CheckpointManager, ParamCheckpointType
from torchtitan.components.data import (
    FirstFitPackingConfig,
    GrainDataLoader,
    HuggingFaceRandomAccessSource,
    SingleDatasetConfig,
)
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import CallableFunction, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import LoRATransform, transform_model_config_
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer

from torchtitan_recipes.decision.qwen3 import AnswerTokenLoss

from .data import DecisionProcessor, SlotCrossEntropyLoss
from .format import NUM_SLOTS
from .model import decision_model_config

HF_ASSETS = "./assets/hf/gemma-4-26B-A4B-it"
TRAIN_DATA = "./assets/hf/decision_gemma4_data/train.jsonl"
LORA_TARGETS = [
    "qkv.wq",
    "qkv.wk",
    "qkv.wv",
    "attention.wo",
    # The dense FFN only; the routed experts are not adapted.
    "feed_forward.w13",
    "feed_forward.w2",
]
_MAX_DOCUMENTS = 64


def lora_transform(rank: int = 32, alpha: float = 64.0, *, readout: str) -> LoRATransform:
    """Rank and alpha of the released GEV adapter. No LoRA dropout (unsupported)."""
    return LoRATransform(
        rank=rank,
        alpha=alpha,
        target_modules=LORA_TARGETS,
        trainable_modules=["lm_head"] if readout == "slots" else [],
    )


def _new_head_type(key: str) -> ParamCheckpointType:
    """Full fine-tune with the slots head: the base checkpoint holds no head."""
    if key.startswith("lm_head."):
        return ParamCheckpointType.NEW
    return ParamCheckpointType.CHECKPOINT


def _lora_type(transform: LoRATransform):
    def param_checkpoint_type(key: str) -> ParamCheckpointType:
        if key.startswith("lm_head.") and "lm_head" in transform.trainable_modules:
            return ParamCheckpointType.NEW
        return transform.param_checkpoint_type(key)

    return param_checkpoint_type


def _recipe(*, readout: str, lora: bool, seq_len: int = 4096) -> Trainer.Config:
    parallelism = ParallelismConfig()  # FSDP over all GPUs
    model_config = decision_model_config(
        "26b_a4b",
        readout=readout,
        parallelism=parallelism,
        seq_len=seq_len,
        attn_backend="flex",  # FlexAttention on all layers, sliding and global
        hf_assets_path=HF_ASSETS,
    )
    lr = 1e-4 if lora else 5e-6
    checkpointer = CheckpointManager.Config(
        initial_load_in_hf=True,
        export_dtype="bfloat16",
    )
    if lora:
        transform = lora_transform(readout=readout)
        model_config = transform_model_config_(model_config, [transform])
        # HF export does not cover adapters: keep the last step checkpoint, which
        # holds adapters and head only, and convert it with adapter_io.py.
        checkpointer.model_param_checkpoint_type_map = CallableFunction.Config(
            fn=_lora_type(transform)
        )
        checkpointer.last_save_model_only = False
    else:
        checkpointer.last_save_in_hf = True
        if readout == "slots":
            checkpointer.model_param_checkpoint_type_map = CallableFunction.Config(
                fn=_new_head_type
            )

    if readout == "slots":
        loss_fn = SlotCrossEntropyLoss.Config()
    else:
        loss_fn = CrossEntropyLoss.Config(
            global_vocab_size=decoder_vocab_size(model_config)
        )
    optimizers = [AdamW.Config(pattern=r".*", lr=lr, weight_decay=0.0)]
    if readout == "slots":
        # The head starts from random weights; first matching pattern wins.
        optimizers.insert(
            0, AdamW.Config(pattern=r"lm_head", lr=1e-3, weight_decay=0.0)
        )
        assert model_config.lm_head.out_features == NUM_SLOTS

    return Trainer.Config(
        loss=AnswerTokenLoss.Config(
            loss_fn=loss_fn, max_num_supervised=_MAX_DOCUMENTS
        ),
        hf_assets_path=HF_ASSETS,
        model=model_config,
        parallelism=parallelism,
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(optimizers=optimizers),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=15,
                decay_ratio=0.9,
                decay_type="cosine",
                min_lr_factor=0.1,
            ),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=seq_len, steps=150
        ),
        dataloader=GrainDataLoader.Config(
            dataset=FirstFitPackingConfig(
                dataset=SingleDatasetConfig(
                    source=HuggingFaceRandomAccessSource.Config(
                        path="json",
                        split="train",
                        load_dataset_kwargs={"data_files": TRAIN_DATA},
                    ),
                    processor=DecisionProcessor.Config(readout=readout),
                ),
            ),
            max_num_documents=_MAX_DOCUMENTS,
        ),
        metrics=MetricsProcessor.Config(log_freq=5),
        checkpointer=checkpointer,
        activation_remat=FullActivationRematConfig(),
    )


def decision_gemma4_26b_full_letter() -> Trainer.Config:
    return _recipe(readout="letter", lora=False)


def decision_gemma4_26b_full_slots() -> Trainer.Config:
    return _recipe(readout="slots", lora=False)


def decision_gemma4_26b_lora_letter() -> Trainer.Config:
    return _recipe(readout="letter", lora=True)


def decision_gemma4_26b_lora_slots() -> Trainer.Config:
    return _recipe(readout="slots", lora=True)
