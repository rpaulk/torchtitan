# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mistral Small 3.1 24B (text model) recipes.

``--module torchtitan_recipes.models.mistral_small3``; see ``DENSE_RECIPES.md``.
"""

from torchtitan.models.llama3.mistral3 import build_model_config
from torchtitan.trainer import Trainer

from . import common, local_data

SPEC = common.ModelSpec(
    name="mistral_small_3_1_24b",
    hf_name="Mistral-Small-3.1-24B-Instruct-2503",
    build_model_config=build_model_config,
    flavor="24B",
    chat_template="",
    end_of_turn_token="</s>",
    lora_targets=("wqkv", "wo", "w13", "w2"),
)


def _chat_processor() -> common.TemplateChatProcessor.Config:
    # The tokenizer's own template, including its dated default system prompt.
    return common.TemplateChatProcessor.Config(
        messages_fn=common.dolly_messages, end_of_turn_token=SPEC.end_of_turn_token
    )


def mistral_small_3_1_24b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.pretrain(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    return local_data.with_local_data(config)


def mistral_small_3_1_24b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.continued_pretrain(
        SPEC, attn_backend="flex", hf_assets_path=hf_assets_path
    )
    # At the shared 1e-5 the C4 loss ended above that of the frozen released
    # weights on the same batches; at 1e-6 it stayed below.
    for optimizer in config.optim.optimizer.optimizers:
        # pyrefly: ignore [missing-attribute]
        optimizer.lr = 1e-6
    return local_data.with_local_data(config)


def mistral_small_3_1_24b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.sft(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    return local_data.with_chat_data(config, _chat_processor())


def mistral_small_3_1_24b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.lora(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    return local_data.with_chat_data(config, _chat_processor())
