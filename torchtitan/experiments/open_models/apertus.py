# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Apertus 8B recipes: ``--module torchtitan.experiments.open_models.apertus``."""

from torchtitan.models.apertus import build_model_config
from torchtitan.trainer import Trainer

from . import common

SPEC = common.ModelSpec(
    name="apertus_8b",
    hf_name="Apertus-8B-2509",
    build_model_config=build_model_config,
    flavor="8B",
    # The template of swiss-ai/Apertus-8B-Instruct-2509. Its default system
    # prompt contains the current date.
    chat_template="apertus_instruct.jinja",
    end_of_turn_token="<|assistant_end|>",
    lora_targets=("wqkv", "wo", "w1", "w2"),
)


def apertus_8b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    return common.pretrain(SPEC, hf_assets_path=hf_assets_path)


def apertus_8b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return common.continued_pretrain(SPEC, hf_assets_path=hf_assets_path)


def apertus_8b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return common.sft(SPEC, hf_assets_path=hf_assets_path)


def apertus_8b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return common.lora(SPEC, hf_assets_path=hf_assets_path)
