# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""ServiceNow Apriel 1.6 15B Thinker (text model) recipes.

``--module torchtitan_recipes.models.apriel``; see ``MARIN_APRIEL_RNJ_RECIPES.md``.
"""

from torchtitan.models.mistral3 import build_model_config
from torchtitan.trainer import Trainer

from . import common, local_data

SPEC = common.ModelSpec(
    name="apriel_1_6_15b",
    hf_name="Apriel-1.6-15b-Thinker",
    build_model_config=build_model_config,
    flavor="15B",
    chat_template="apriel_instruct.jinja",
    end_of_turn_token="<|end|>",
    lora_targets=("wqkv", "wo", "w13", "w2"),
)


def _processor(spec: common.ModelSpec) -> local_data.ReleasedChatProcessor.Config:
    # The released template renders training turns only with a variable set and
    # always opens a reasoning turn; this one renders the same text.
    return local_data.ReleasedChatProcessor.Config(
        messages_fn=common.dolly_messages,
        end_of_turn_token=spec.end_of_turn_token,
        chat_template_path=str(common.CHAT_TEMPLATE_DIR / spec.chat_template),
    )


def _pretrain(spec: common.ModelSpec, assets: str | None) -> Trainer.Config:
    config = common.pretrain(spec, attn_backend="flex", hf_assets_path=assets)
    return local_data.with_text_data(config)


def _cpt(spec: common.ModelSpec, assets: str | None) -> Trainer.Config:
    config = common.continued_pretrain(
        spec, attn_backend="flex", hf_assets_path=assets
    )
    return local_data.with_text_data(config)


def _sft(spec: common.ModelSpec, assets: str | None) -> Trainer.Config:
    config = common.sft(spec, attn_backend="flex", hf_assets_path=assets)
    return local_data.with_chat_data(config, _processor(spec))


def _lora(spec: common.ModelSpec, assets: str | None) -> Trainer.Config:
    config = common.lora(spec, attn_backend="flex", hf_assets_path=assets)
    return local_data.with_chat_data(config, _processor(spec))


def apriel_1_6_15b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    return _pretrain(SPEC, hf_assets_path)


def apriel_1_6_15b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return _cpt(SPEC, hf_assets_path)


def apriel_1_6_15b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return _sft(SPEC, hf_assets_path)


def apriel_1_6_15b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return _lora(SPEC, hf_assets_path)
