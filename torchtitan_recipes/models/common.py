# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pretrain, continued pretrain, SFT and LoRA recipes shared by the models here."""

import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from renderers import Message

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.dataset import SingleDatasetConfig
from torchtitan.components.data.packing import FirstFitPackingConfig
from torchtitan.components.data.sources import HuggingFaceRandomAccessSource
from torchtitan.components.data.text_datasets import ChatProcessor, DATASETS
from torchtitan.components.data.types import DatasetBuildContext
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.components.validator import Validator
from torchtitan.config import CallableFunction, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import apply_transforms, LoRATransform
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.base.model import BaseModel
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.observability.metrics import MetricsProcessor, TensorBoardLogger
from torchtitan.trainer import Trainer

CHAT_TEMPLATE_DIR = Path(__file__).parent / "chat_templates"

# Dolly has one split; the last rows are held out for validation.
SFT_DATASET = "databricks/databricks-dolly-15k"
SFT_TRAIN_SPLIT = "train[:-500]"
SFT_HELDOUT_SPLIT = "train[-500:]"

# The adapter settings of ``lora``; ``export_lora.py`` merges with the same ones.
LORA_RANK = 16
LORA_ALPHA = 32.0


@dataclass(frozen=True, kw_only=True)
class ModelSpec:
    """What differs between the models that share these recipes."""

    name: str
    """Used for checkpoint folders and the default assets path."""
    hf_name: str
    """Released checkpoint directory name."""
    build_model_config: Callable[..., BaseModel.Config]
    """Must accept ``hf_assets_path``."""
    flavor: str
    chat_template: str
    """File name in ``CHAT_TEMPLATE_DIR``."""
    end_of_turn_token: str
    """Token the chat template ends an assistant turn with."""
    lora_targets: tuple[str, ...]

    def default_assets_path(self) -> str:
        env = f"{self.name.upper()}_HF_ASSETS_PATH"
        return os.environ.get(env, f"./assets/hf/{self.hf_name}")


class _WithoutBos:
    """The tokenizer, adding no BOS beyond what the chat template renders."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    def encode(self, text: str, **kwargs: Any) -> list[int]:
        return self._tokenizer.encode(text, **{**kwargs, "add_bos": False})

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tokenizer, name)


class TemplateChatProcessor(ChatProcessor):
    """``ChatProcessor`` with the chat template and turn end of a released model.

    The released base checkpoints ship no chat template, and their end-of-text
    token can differ from the one that ends a chat turn (Apertus).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(ChatProcessor.Config):
        end_of_turn_token: str
        """Token the chat template ends an assistant turn with."""
        chat_template_path: str | None = None
        """Template file replacing the tokenizer's own."""
        chat_template_prefix: str = ""
        """Jinja put before the template file, to set its variables."""
        add_bos: bool = False
        """Prepend the tokenizer's BOS to text that does not start with it.
        False gives the token ids of ``transformers``."""

    def __init__(self, config: Config, *, context: DatasetBuildContext) -> None:
        super().__init__(config, context=context)
        if config.chat_template_path is not None:
            context.tokenizer.set_chat_template(
                config.chat_template_prefix
                + Path(config.chat_template_path).read_text()
            )
        # pyrefly: ignore [missing-attribute]
        eos_id = context.tokenizer.token_to_id(config.end_of_turn_token)
        if eos_id is None:
            raise ValueError(f"Tokenizer has no {config.end_of_turn_token!r} token")
        self._eos_id = eos_id
        if not config.add_bos:
            # pyrefly: ignore [bad-assignment]
            self._tokenizer = _WithoutBos(context.tokenizer)


def is_kept(sample: Any) -> bool:
    """The processors return None for samples they cannot use."""
    return sample is not None


def dolly_messages(row: dict[str, Any]) -> list[Message]:
    """One user turn (instruction and optional context) and the answer."""
    user = row["instruction"]
    if row["context"]:
        user = f"{user}\n\n{row['context']}"
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": row["response"]},
    ]


def _model_config(
    spec: ModelSpec,
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
    attn_backend: str,
    hf_assets_path: str,
) -> BaseModel.Config:
    return spec.build_model_config(
        spec.flavor,
        seq_len=seq_len,
        parallelism=parallelism,
        attn_backend=attn_backend,
        hf_assets_path=hf_assets_path,
    )


def _optim(*, lr: float, warmup_steps: int, weight_decay: float) -> Optim.Config:
    return Optim.Config(
        optimizer=OptimizersContainer.Config(
            optimizers=[
                AdamW.Config(pattern=r".*", lr=lr, weight_decay=weight_decay),
            ]
        ),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=warmup_steps,
            decay_ratio=0.8,
            decay_type="cosine",
            min_lr_factor=0.1,
        ),
    )


def _trainer(
    spec: ModelSpec,
    *,
    run_name: str,
    hf_assets_path: str | None,
    seq_len: int,
    attn_backend: str,
    steps: int,
    optim: Optim.Config,
    dataloader: GrainDataLoader.Config,
    load_hf: bool,
    export_hf: bool = True,
) -> Trainer.Config:
    parallelism = ParallelismConfig()
    assets = hf_assets_path or spec.default_assets_path()
    model_config = _model_config(
        spec,
        seq_len=seq_len,
        parallelism=parallelism,
        attn_backend=attn_backend,
        hf_assets_path=assets,
    )
    return Trainer.Config(
        model=model_config,
        hf_assets_path=assets,
        parallelism=parallelism,
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_config),
            ),
        ),
        optim=optim,
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=seq_len, steps=steps
        ),
        dataloader=dataloader,
        activation_remat=FullActivationRematConfig(),
        metrics=MetricsProcessor.Config(loggers=[TensorBoardLogger.Config()]),
        checkpointer=CheckpointManager.Config(
            folder=f"checkpoint_{spec.name}_{run_name}",
            interval=500,
            keep_latest_k=2,
            initial_load_in_hf=load_hf,
            last_save_in_hf=export_hf,
            export_dtype="bfloat16",
        ),
        validator=None,
    )


def _c4_dataloader(seq_len: int) -> GrainDataLoader.Config:
    return GrainDataLoader.Config(
        # Sixteen document slots per 8K tokens.
        max_num_documents=max(16, seq_len // 512),
        dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4"]),
    )


def pretrain(
    spec: ModelSpec,
    *,
    seq_len: int = 8192,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> Trainer.Config:
    """C4 pretraining from random weights. Only the tokenizer comes from HF."""
    return _trainer(
        spec,
        run_name="pretrain",
        hf_assets_path=hf_assets_path,
        seq_len=seq_len,
        attn_backend=attn_backend,
        steps=10_000,
        optim=_optim(lr=3e-4, warmup_steps=600, weight_decay=0.1),
        dataloader=_c4_dataloader(seq_len),
        load_hf=False,
    )


def continued_pretrain(
    spec: ModelSpec,
    *,
    seq_len: int = 8192,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> Trainer.Config:
    """C4 continued pretraining from the released weights."""
    return _trainer(
        spec,
        run_name="cpt",
        hf_assets_path=hf_assets_path,
        seq_len=seq_len,
        attn_backend=attn_backend,
        steps=1000,
        optim=_optim(lr=1e-5, warmup_steps=100, weight_decay=0.1),
        dataloader=_c4_dataloader(seq_len),
        load_hf=True,
    )


def _sft_dataset(spec: ModelSpec, split: str) -> SingleDatasetConfig:
    return SingleDatasetConfig(
        source=HuggingFaceRandomAccessSource.Config(path=SFT_DATASET, split=split),
        processor=TemplateChatProcessor.Config(
            messages_fn=dolly_messages,
            chat_template_path=str(CHAT_TEMPLATE_DIR / spec.chat_template),
            # transformers passes tools=None when there are none; the OLMo
            # template tells that apart from an undefined variable.
            chat_template_prefix="{%- set tools = tools if tools is defined else none -%}",
            end_of_turn_token=spec.end_of_turn_token,
            add_bos=True,
        ),
        post_filters=(is_kept,),
    )


def _sft_dataloader(
    spec: ModelSpec, split: str, seq_len: int
) -> GrainDataLoader.Config:
    return GrainDataLoader.Config(
        # Samples are kept whole and attend only to themselves.
        max_num_documents=max(16, seq_len // 128),
        dataset=FirstFitPackingConfig(dataset=_sft_dataset(spec, split)),
    )


def _sft_trainer(
    spec: ModelSpec,
    *,
    run_name: str,
    seq_len: int,
    attn_backend: str,
    hf_assets_path: str | None,
    lr: float,
    export_hf: bool,
) -> Trainer.Config:
    config = _trainer(
        spec,
        run_name=run_name,
        hf_assets_path=hf_assets_path,
        seq_len=seq_len,
        attn_backend=attn_backend,
        steps=1000,
        optim=_optim(lr=lr, warmup_steps=20, weight_decay=0.0),
        dataloader=_sft_dataloader(spec, SFT_TRAIN_SPLIT, seq_len),
        load_hf=True,
        export_hf=export_hf,
    )
    config.validator = Validator.Config(
        freq=50,
        steps=8,
        dataloader=_sft_dataloader(spec, SFT_HELDOUT_SPLIT, seq_len),
    )
    return config


def sft(
    spec: ModelSpec,
    *,
    seq_len: int = 4096,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> Trainer.Config:
    """Full-weight SFT on Dolly from the released weights."""
    return _sft_trainer(
        spec,
        run_name="sft",
        seq_len=seq_len,
        attn_backend=attn_backend,
        hf_assets_path=hf_assets_path,
        lr=5e-6,
        export_hf=True,
    )


def lora(
    spec: ModelSpec,
    *,
    seq_len: int = 4096,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> Trainer.Config:
    """LoRA SFT on Dolly. Checkpoints hold only the adapters.

    The final export is a full DCP model; ``export_lora.py`` merges it to HF.
    """
    config = _sft_trainer(
        spec,
        run_name="lora",
        seq_len=seq_len,
        attn_backend=attn_backend,
        hf_assets_path=hf_assets_path,
        lr=1e-4,
        export_hf=False,
    )
    transform = LoRATransform(
        rank=LORA_RANK, alpha=LORA_ALPHA, target_modules=list(spec.lora_targets)
    )
    config = apply_transforms(config, [transform])
    assert config.checkpointer is not None
    config.checkpointer = replace(
        config.checkpointer,
        model_param_checkpoint_type_map=CallableFunction.Config(
            fn=transform.param_checkpoint_type
        ),
    )
    return config
