# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HyperCLOVA X SEED Think recipes: 14B and the text decoder of 32B.

``--module torchtitan_recipes.models.hyperclovax``; data is as in ``local_data``.

The 32B recipes train on text with the decoder only, so an exported checkpoint
has no vision tower.
"""

from pathlib import Path

from torchtitan.models.hyperclovax import build_model_config
from torchtitan.trainer import Trainer

from . import common, local_data

SPEC_14B = common.ModelSpec(
    name="hyperclovax_14b",
    hf_name="HyperCLOVAX-SEED-Think-14B",
    build_model_config=build_model_config,
    flavor="14B",
    chat_template="",
    end_of_turn_token="<|endofturn|>",
    lora_targets=("wqkv", "wo", "w13", "w2"),
)

SPEC_32B = common.ModelSpec(
    name="hyperclovax_32b",
    hf_name="HyperCLOVAX-SEED-Think-32B",
    build_model_config=build_model_config,
    flavor="32B",
    chat_template="",
    end_of_turn_token="<|im_end|>",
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


def hyperclovax_14b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    return _pretrain(SPEC_14B, hf_assets_path)


def hyperclovax_14b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return _cpt(SPEC_14B, hf_assets_path)


def hyperclovax_14b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return _sft(SPEC_14B, hf_assets_path)


def hyperclovax_14b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return _lora(SPEC_14B, hf_assets_path)


def hyperclovax_32b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    return _pretrain(SPEC_32B, hf_assets_path)


def hyperclovax_32b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return _cpt(SPEC_32B, hf_assets_path)


def hyperclovax_32b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return _sft(SPEC_32B, hf_assets_path)


def hyperclovax_32b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return _lora(SPEC_32B, hf_assets_path)
