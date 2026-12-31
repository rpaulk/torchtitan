# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Granite 4.2 3B recipes.

``--module torchtitan_recipes.models.granite4``; see ``DENSE_RECIPES.md``.
"""

from pathlib import Path

from torchtitan.models.llama3.granite import build_model_config
from torchtitan.trainer import Trainer

from . import common, local_data

SPEC = common.ModelSpec(
    name="granite_4_2_3b",
    hf_name="granite-4.2-3b",
    build_model_config=build_model_config,
    flavor="4.2-3B",
    chat_template="",
    end_of_turn_token="<|im_end|>",
    lora_targets=("wqkv", "wo", "w13", "w2"),
)


def _chat_processor(assets_path: str) -> local_data.ReleasedChatProcessor.Config:
    # The released template. Answers here carry no reasoning, so thinking is off:
    # the generation prompt then matches the empty think block of the answer.
    return local_data.ReleasedChatProcessor.Config(
        messages_fn=common.dolly_messages,
        end_of_turn_token=SPEC.end_of_turn_token,
        chat_template_path=str(Path(assets_path) / "chat_template.jinja"),
        chat_template_prefix="{%- set enable_thinking = false -%}",
    )


def granite_4_2_3b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.pretrain(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    return local_data.with_text_data(config)


def granite_4_2_3b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.continued_pretrain(
        SPEC, attn_backend="flex", hf_assets_path=hf_assets_path
    )
    return local_data.with_text_data(config)


def granite_4_2_3b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.sft(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    return local_data.with_chat_data(config, _chat_processor(config.hf_assets_path))


def granite_4_2_3b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.lora(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    return local_data.with_chat_data(config, _chat_processor(config.hf_assets_path))
