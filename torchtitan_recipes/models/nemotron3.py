# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Nemotron 3 Ultra 550B recipes.

``--module torchtitan_recipes.models.nemotron3``. Point
``NEMOTRON_3_ULTRA_550B_HF_ASSETS_PATH`` at the released folder.

561B parameters. The recipes train all in bfloat16 (weights, gradients and AdamW
moments on the accelerator): a 10-step SFT run on 32 GPUs with FSDP peaked at 273
GiB per GPU. The float32 optimizer state has not been run at this size. Run with
``PYTORCH_ALLOC_CONF=expandable_segments:True``.
FSDP only: expert, tensor and context parallelism are not supported. The MTP head
is loaded and exported but not trained.
"""

import os

from torchtitan.models.nemotron3 import build_model_config
from torchtitan.trainer import Trainer

from . import common, local_data

SPEC = common.ModelSpec(
    name="nemotron_3_ultra_550b",
    hf_name="NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
    build_model_config=build_model_config,
    flavor="3_ultra_550b_a55b",
    chat_template="",
    end_of_turn_token="<|im_end|>",
    lora_targets=(),
)


def _full_weights(config: Trainer.Config) -> Trainer.Config:
    """All-bfloat16 training; see the module docstring."""
    config.precision.dtype = "bfloat16"
    # Loading this size takes far longer than the default collective timeout.
    config.comm.train_timeout_seconds = 7200
    return config


def nemotron_3_ultra_550b_pretrain(
    hf_assets_path: str | None = None,
) -> Trainer.Config:
    config = common.pretrain(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    return local_data.with_text_data(_full_weights(config))


def nemotron_3_ultra_550b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.continued_pretrain(
        SPEC, attn_backend="flex", hf_assets_path=hf_assets_path
    )
    return local_data.with_text_data(_full_weights(config))


def nemotron_3_ultra_550b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.sft(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    # The released template with thinking off: then the generation prompt ends in the
    # "<think></think>" the template writes before an answer without reasoning, so
    # prompt and answer can be told apart.
    processor = local_data.ReleasedChatProcessor.Config(
        messages_fn=common.dolly_messages,
        end_of_turn_token=SPEC.end_of_turn_token,
        chat_template_path=os.path.join(config.hf_assets_path, "chat_template.jinja"),
        chat_template_prefix="{%- set enable_thinking = false -%}",
    )
    return local_data.with_chat_data(_full_weights(config), processor)
