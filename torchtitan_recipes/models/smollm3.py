# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SmolLM3 3B recipes.

``--module torchtitan_recipes.models.smollm3``; see ``DENSE_RECIPES.md``.
"""

from torchtitan.models.llama3.smollm3 import build_model_config
from torchtitan.trainer import Trainer

from . import common, local_data

SPEC = common.ModelSpec(
    name="smollm3_3b",
    hf_name="SmolLM3-3B-Base",
    build_model_config=build_model_config,
    flavor="3B",
    chat_template="smollm3_chatml.jinja",
    end_of_turn_token="<|im_end|>",
    lora_targets=("wqkv", "wo", "w13", "w2"),
)


def _chat_processor() -> local_data.ReleasedChatProcessor.Config:
    # The base checkpoint has no chat template; this is a plain ChatML one, not
    # the template of the SmolLM3 instruct release.
    return local_data.ReleasedChatProcessor.Config(
        messages_fn=common.dolly_messages,
        end_of_turn_token=SPEC.end_of_turn_token,
        chat_template_path=str(common.CHAT_TEMPLATE_DIR / SPEC.chat_template),
    )


def smollm3_3b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.pretrain(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    return local_data.with_text_data(config)


def smollm3_3b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.continued_pretrain(
        SPEC, attn_backend="flex", hf_assets_path=hf_assets_path
    )
    return local_data.with_text_data(config)


def smollm3_3b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.sft(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    return local_data.with_chat_data(config, _chat_processor())


def smollm3_3b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.lora(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    return local_data.with_chat_data(config, _chat_processor())
