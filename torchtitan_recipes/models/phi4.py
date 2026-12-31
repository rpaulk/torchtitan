# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Phi-4 14B recipes.

``--module torchtitan_recipes.models.phi4``; see ``DENSE_RECIPES.md``.
"""

from torchtitan.models.llama3.phi4 import build_model_config
from torchtitan.trainer import Trainer

from . import common, local_data

SPEC = common.ModelSpec(
    name="phi4_14b",
    hf_name="phi-4",
    build_model_config=build_model_config,
    flavor="14B",
    chat_template="",
    end_of_turn_token="<|im_end|>",
    lora_targets=("wqkv", "wo", "w13", "w2"),
)


def _chat_processor() -> local_data.ReleasedChatProcessor.Config:
    # The tokenizer's own template.
    return local_data.ReleasedChatProcessor.Config(
        messages_fn=common.dolly_messages, end_of_turn_token=SPEC.end_of_turn_token
    )


def phi4_14b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.pretrain(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    return local_data.with_text_data(config)


def phi4_14b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.continued_pretrain(
        SPEC, attn_backend="flex", hf_assets_path=hf_assets_path
    )
    return local_data.with_text_data(config)


def phi4_14b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.sft(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    return local_data.with_chat_data(config, _chat_processor())


def phi4_14b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.lora(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    return local_data.with_chat_data(config, _chat_processor())
