# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Llama 4 Scout recipes: ``--module torchtitan_recipes.models.llama4``.

Text only: an HF export copies the vision weights of the source checkpoint.
Pretrain and continued pretrain default to the base checkpoint
(``LLAMA4_SCOUT_HF_ASSETS_PATH``), SFT and LoRA to the Instruct one
(``LLAMA4_SCOUT_INSTRUCT_HF_ASSETS_PATH``), whose chat template they use.
Scout's weights are about 217 GB in bfloat16, so these need several GPUs.
"""

from dataclasses import replace
from functools import partial

from torchtitan.models.llama4 import build_model_config
from torchtitan.trainer import Trainer

from . import common, local_data

SPEC = common.ModelSpec(
    name="llama4_scout",
    hf_name="Llama-4-Scout-17B-16E",
    build_model_config=build_model_config,
    flavor="17B-16E",
    chat_template="",
    end_of_turn_token="<|eot|>",
    lora_targets=("wqkv", "wo", "w13", "w2"),
)
INSTRUCT_SPEC = replace(
    SPEC, name="llama4_scout_instruct", hf_name="Llama-4-Scout-17B-16E-Instruct"
)


def _slow_export(config: Trainer.Config) -> Trainer.Config:
    # Writing a checkpoint of this size to network storage takes longer than the
    # default 100 s collective timeout.
    config.comm.train_timeout_seconds = 1800
    return config


def _chat_processor() -> local_data.ReleasedChatProcessor.Config:
    # The Instruct tokenizer's own template.
    return local_data.ReleasedChatProcessor.Config(
        messages_fn=common.dolly_messages,
        end_of_turn_token=INSTRUCT_SPEC.end_of_turn_token,
    )


def llama4_scout_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    # From random weights the router needs the load-balancing loss.
    spec = replace(
        SPEC,
        build_model_config=partial(build_model_config, load_balance_loss_coeff=1e-3),
    )
    # ``common`` passes hf_assets_path only to builders whose signature has it,
    # which a partial of ``build_model_config`` keeps.
    config = common.pretrain(spec, hf_assets_path=hf_assets_path)
    return local_data.with_text_data(_slow_export(config))


def llama4_scout_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.continued_pretrain(SPEC, hf_assets_path=hf_assets_path)
    return local_data.with_text_data(_slow_export(config))


def llama4_scout_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.sft(INSTRUCT_SPEC, hf_assets_path=hf_assets_path)
    return local_data.with_chat_data(_slow_export(config), _chat_processor())


def llama4_scout_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.lora(INSTRUCT_SPEC, hf_assets_path=hf_assets_path)
    return local_data.with_chat_data(_slow_export(config), _chat_processor())
