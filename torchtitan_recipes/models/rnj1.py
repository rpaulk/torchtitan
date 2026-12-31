# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Essential AI Rnj-1 and Rnj-1.5 8B recipes.

``--module torchtitan_recipes.models.rnj1``; see ``MARIN_APRIEL_RNJ_RECIPES.md``.
"""

from torchtitan.models.rnj1 import build_model_config
from torchtitan.trainer import Trainer

from . import common, local_data


def _spec(name: str, hf_name: str, flavor: str) -> common.ModelSpec:
    return common.ModelSpec(
        name=name,
        hf_name=hf_name,
        build_model_config=build_model_config,
        flavor=flavor,
        chat_template="",
        end_of_turn_token="<|eot_id|>",
        lora_targets=("wqkv", "wo", "w13", "w2"),
    )


SPEC_1 = _spec("rnj1_8b", "rnj-1", "8B")
SPEC_1_5 = _spec("rnj1_5_8b", "rnj-1.5-instruct", "1.5-8B")


def _processor(spec: common.ModelSpec) -> local_data.ReleasedChatProcessor.Config:
    # The tokenizer's own template, including its default system prompt.
    return local_data.ReleasedChatProcessor.Config(
        messages_fn=common.dolly_messages, end_of_turn_token=spec.end_of_turn_token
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


def rnj1_8b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    return _pretrain(SPEC_1, hf_assets_path)


def rnj1_8b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return _cpt(SPEC_1, hf_assets_path)


def rnj1_8b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return _sft(SPEC_1, hf_assets_path)


def rnj1_8b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return _lora(SPEC_1, hf_assets_path)


def rnj1_5_8b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    return _pretrain(SPEC_1_5, hf_assets_path)


def rnj1_5_8b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return _cpt(SPEC_1_5, hf_assets_path)


def rnj1_5_8b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return _sft(SPEC_1_5, hf_assets_path)


def rnj1_5_8b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return _lora(SPEC_1_5, hf_assets_path)
