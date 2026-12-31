# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""LG EXAONE recipes: 4.0 1.2B and the text decoder of 4.5 33B.

``--module torchtitan_recipes.models.exaone4``; data is as in ``local_data``.

The 33B recipes train on text with the decoder only, so an exported checkpoint
has no vision tower.
"""

from pathlib import Path

from torchtitan.models.exaone4 import build_model_config
from torchtitan.trainer import Trainer

from . import common, local_data

SPEC_1P2B = common.ModelSpec(
    name="exaone4_1p2b",
    hf_name="EXAONE-4.0-1.2B",
    build_model_config=build_model_config,
    flavor="4.0-1.2B",
    chat_template="",
    end_of_turn_token="[|endofturn|]",
    lora_targets=("wqkv", "wo", "w13", "w2"),
)

SPEC_33B = common.ModelSpec(
    name="exaone4_5_33b",
    hf_name="EXAONE-4.5-33B",
    build_model_config=build_model_config,
    flavor="4.5-33B",
    chat_template="",
    end_of_turn_token="<|endofturn|>",
    lora_targets=("wqkv", "wo", "w13", "w2"),
)


def _chat_processor(
    spec: common.ModelSpec, assets_path: str
) -> local_data.ReleasedChatProcessor.Config:
    # The released template. Answers here carry no reasoning, so thinking is off
    # where the template has that switch.
    return local_data.ReleasedChatProcessor.Config(
        messages_fn=common.dolly_messages,
        end_of_turn_token=spec.end_of_turn_token,
        chat_template_path=str(Path(assets_path) / "chat_template.jinja"),
        chat_template_prefix="{%- set enable_thinking = false -%}",
    )


def _pretrain(spec: common.ModelSpec, hf_assets_path: str | None) -> Trainer.Config:
    config = common.pretrain(spec, attn_backend="flex", hf_assets_path=hf_assets_path)
    return local_data.with_text_data(config)


def _cpt(spec: common.ModelSpec, hf_assets_path: str | None) -> Trainer.Config:
    config = common.continued_pretrain(
        spec, attn_backend="flex", hf_assets_path=hf_assets_path
    )
    return local_data.with_text_data(config)


def _sft(spec: common.ModelSpec, hf_assets_path: str | None) -> Trainer.Config:
    config = common.sft(spec, attn_backend="flex", hf_assets_path=hf_assets_path)
    processor = _chat_processor(spec, config.hf_assets_path)
    return local_data.with_chat_data(config, processor)


def _lora(spec: common.ModelSpec, hf_assets_path: str | None) -> Trainer.Config:
    config = common.lora(spec, attn_backend="flex", hf_assets_path=hf_assets_path)
    processor = _chat_processor(spec, config.hf_assets_path)
    return local_data.with_chat_data(config, processor)


def exaone4_1p2b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    return _pretrain(SPEC_1P2B, hf_assets_path)


def exaone4_1p2b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return _cpt(SPEC_1P2B, hf_assets_path)


def exaone4_1p2b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return _sft(SPEC_1P2B, hf_assets_path)


def exaone4_1p2b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return _lora(SPEC_1P2B, hf_assets_path)


def exaone4_5_33b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    return _pretrain(SPEC_33B, hf_assets_path)


def exaone4_5_33b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return _cpt(SPEC_33B, hf_assets_path)


def exaone4_5_33b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return _sft(SPEC_33B, hf_assets_path)


def exaone4_5_33b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return _lora(SPEC_33B, hf_assets_path)
