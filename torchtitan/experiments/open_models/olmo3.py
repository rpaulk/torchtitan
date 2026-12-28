# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""OLMo 3 7B recipes: ``--module torchtitan.experiments.open_models.olmo3``."""

from torchtitan.models.olmo3 import build_model_config
from torchtitan.trainer import Trainer

from . import common

SPEC = common.ModelSpec(
    name="olmo3_7b",
    hf_name="Olmo-3-1025-7B",
    build_model_config=build_model_config,
    flavor="7B",
    # The template of allenai/Olmo-3-7B-Instruct.
    chat_template="olmo3_instruct.jinja",
    end_of_turn_token="<|endoftext|>",
    lora_targets=("wqkv", "wo", "w13", "w2"),
)


def olmo3_7b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    return common.pretrain(SPEC, hf_assets_path=hf_assets_path)


def olmo3_7b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return common.continued_pretrain(SPEC, hf_assets_path=hf_assets_path)


def olmo3_7b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return common.sft(SPEC, hf_assets_path=hf_assets_path)


def olmo3_7b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return common.lora(SPEC, hf_assets_path=hf_assets_path)
